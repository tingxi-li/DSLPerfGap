"""Trace RQ1 changes into an isolated real invocation, one site and all sites."""
from collections import defaultdict
from statistics import median

from .build import RESULTS
from .design import read
from .fidelity import join
from .graph_report import (COUNTS, N, ROOT, STUDIES, by, cluster, confirm, describe_cell,
                           extract, process, request_effect)
from .model_sensitivity import PRIMARY, DIRECTIONS
from .position import PANELS, placement
from .stats import data, write_csv

ATTENTION = ("kv_history", "attention_scope")
ONLY = ("air_model", "lookup")
VALID = ("inside", "faster", "slower", "unresolved")
CATEGORIES = ("diluted", "diluted_gain", "diluted_loss", "diluted_all", "accumulated",
              "accumulated_gain", "accumulated_loss", "aligned", "reversed",
              "local_to_all", "local_to_one")


def provenance(info, parent):
    p=info["pr"]
    repo=("linkedin/Liger-Kernel" if p==1112 else "flagos-ai/FlagGems" if p in (1046,4579)
          else "flashinfer-ai/flashinfer" if p in (2752,4733,5614,8935) else "vllm-project/vllm")
    assert parent["url"]==f"https://github.com/{repo}/pull/{p}"
    return ("git" if parent["frame"]!="cohort" or info["study"] in ("kv_history","air_model")
            else "extracted")


def development(folder):
    out = {}
    for table, key in (("prs", "dev_gain"), ("native_prs", "gain0")):
        for r in read(folder/(table+".csv")):
            p = int(r["pr"])
            if r["complete"]!="1" or (p==63590) != (table=="native_prs"):
                continue
            out.setdefault(p, []).append(dict(url=r["url"], frame=r["study"],
                 development=r[key], admitted=int(r["primary"]),
                 outside_harm=int(r["n_harm"] if table=="native_prs" else r["n_harm_held"])>0))
    return out


def matched(study, traces):
    """Verify the isolated position is the one selected in the single forward."""
    if study in ONLY:
        if study=="lookup":
            assert len(traces)==3 and all(q["site"]=="model.embed_tokens" for q in traces)
        return "new", "new", 1, 1, 0
    assert study in PANELS and len(traces)==3
    plan=placement(study,traces[0])
    assert all(placement(study,q)==plan for q in traces)
    single, (i,) = plan["middle" if study=="lm_scope" else "first"]
    all_arm, order = plan["all"]
    n=len(order)
    active=n
    if study in ("sites","awq"):
        for t in traces:
            assert t["n"]==n
            sig=t["signatures"][0]
            assert sig["index"]==0 and t["order"][i]==sig["sites"][0]
        if study=="awq":
            active=traces[0]["dequant"]
            assert active in (0,n) and all(t["dequant"]==active for t in traces)
    assert all_arm==PRIMARY[study]
    return single,all_arm,n,active,i


def choose(study,record):
    if study in ATTENTION:
        return record.get("layer")==0 and record.get("phase")=="update"
    if study=="lookup":
        return record.get("phase")=="lookup" and (record.get("pattern")=="real" or record["kind"]=="setup")
    if study in ("sites", "awq"):
        return record.get("phase")=="op" and record.get("index")==0
    return record.get("phase")=="op"


def split(study,paths):
    """Get local measurements only for the preselected site and the common full blocks."""
    local, full, tr = [], [], []
    for path in paths:
        samples=data(path)
        keep=[r for r in samples if r["kind"]=="trace" or
              (choose(study,r) and (r["kind"]!="time" or r["prep"]=="evict"))]
        tr.extend(q for q in keep if q["kind"]=="trace")
        # Use exactly the same validation and event summaries as graph_report.
        req=[]
        extract(study,[r for r in keep if r["kind"]!="trace"],req,[],[])
        assert req and all(q["prep"]=="evict" for q in req)
        for r in keep:
            if r["kind"]!="time":
                continue
            assert r["inner"]==1
            if study not in ATTENTION:
                s=r["samples"]
                req.append(dict(study=study, **describe_cell(study,r), run=r["run"],
                    phase=r["phase"],prep="evict",index=r.get("index"),layer=r.get("layer"),
                    arm="alternate",request=r["request"],valid=1,exact=None,setup_s=0,
                    wall_s=0,**request_effect({**r,"samples":{**s,"old":s["aa"]}},"new")))
        local.extend(req)
        full.extend(r for r in samples if r.get("phase")=="full" and r["kind"]=="time")
    fields=STUDIES[study]
    def common(r):
        return tuple(None if k=="pattern" else r.get(k) for k in fields)
    ops=defaultdict(dict)
    for q in confirm(list(process(local,study)),study):
        g=ops[common(q)]
        assert q["arm"] not in g
        g[q["arm"]]=q
    records=by(full,fields)
    assert records.keys()==ops.keys()
    traces=by(tr,fields)
    for key,blocks in records.items():
        assert sorted((r["run"],r["request"]) for r in blocks)==[(i,j) for i in range(3) for j in range(N)]
        assert all(r["inner"]==1 and len(r["order"])==11 for r in blocks)
        yield dict(study=study,**dict(zip(fields,key))), matched(study,traces.get(key,[])), ops[key], blocks


def threshold(low,high):
    assert 0<low<=high
    return "faster" if high<1/1.1 else "slower" if low>1.20 else "other"


def local_result(local):
    main=local["new"]
    duplicate=local.get("aa")
    alt=local.get("alternate",main)
    flagged=bool(duplicate and any(max(duplicate[f"ratio{i}"],1/duplicate[f"ratio{i}"])>1.05
                    and abs(duplicate[f"delta{i}"])>=2 for i in (1,2)))
    valid=all(q["valid"] and q["valid_screen"] for q in (main,duplicate) if q)
    low,high=min(main["lower"],alt["lower"]),max(main["upper"],alt["upper"])
    state="invalid" if not valid else "unstable" if flagged else threshold(low,high)
    assert bool(duplicate)==("alternate" in local)
    floor=min(abs(x[f"delta{i}"]) for x in (main,alt) for i in (1,2))
    return dict(local_ratio=main["ratio"],local_old_us=main["old_us"],local_delta=main["delta"],
                local_lo=low,local_hi=high,local_duplicate=int(bool(duplicate)),local_floor=floor,
                local_primary=threshold(main["lower"],main["upper"]),local=state,
                local2="other" if floor<2 and state in DIRECTIONS else state)


def incremental(blocks,single,all_arm):
    ratios, gaps = [], []
    for i in (1,2):
        fold=[r["samples"] for r in blocks if r["run"]==i]
        assert len(fold)==N
        for denominator in ("old","aa"):
            ratios.append([median(100*(y-x)/z for x,y,z in zip(q[single],q[all_arm],q[denominator],strict=True))
                           for q in fold])
        gaps.append([median(y-x for x,y in zip(q[single],q[all_arm],strict=True)) for q in fold])
    ci=[cluster(group) for group in ratios]
    return dict(extra_us=median(median(g) for g in gaps),extra_pp=median(x[0] for x in ci[::2]),
                extra_lo=min(x[1] for x in ci),extra_hi=max(x[2] for x in ci),
                extra_min=min(map(min,ratios)),extra_max=max(map(max,ratios)))


def classify(local,single,full,lo,hi):
    assert single in VALID and full in VALID and lo<=hi
    a,b,c=[DIRECTIONS.get(x,0) for x in (local,single,full)]
    near=single=="inside"
    grows=near and ((c>0 and lo>1) or (c<0 and hi< -1))
    return dict(diluted=int(bool(a) and near),diluted_gain=int(a<0 and near),
                diluted_loss=int(a>0 and near),diluted_all=int(bool(a) and full=="inside"),
                accumulated=int(grows),accumulated_gain=int(grows and c<0),
                accumulated_loss=int(grows and c>0),aligned=int(grows and c==a),
                reversed=int(b*c<0),local_to_all=int(a*c<0),local_to_one=int(a*b<0))


def endpoint(result,name):
    return {name:result["both_material"],name+"_every":result["every"],
            name+"_ratio":float(result["ratio"]),name+"_delta":float(result["delta"]),
            name+"_lo":float(result["lower"]),name+"_hi":float(result["upper"]),
            name+"_valid":int(result["valid_all"])}


def effects(study,paths,links,baselines):
    for info,scope,local,blocks in split(study,paths):
        single,full,n,active,index=scope
        parent,=links[info["pr"]]
        one=baselines[join(study,info,single)]
        all_row=baselines[join(study,info,full)]
        assert all_row["primary"]=="1" and one["old_us"]==all_row["old_us"]
        result=dict(**info, **parent, model_source=provenance(info,parent), single_arm=single, full_arm=full, site=index,
                    n=n, active=active, model_old_us=float(one["old_us"]),
                    **local_result(local),**endpoint(one,"one"),**endpoint(all_row,"full"),
                    **incremental(blocks,single,full))
        y=result
        invalid=not y["one_valid"] or not y["full_valid"] or y["local"]=="invalid"
        unstable="unstable" in (y["one"],y["full"],y["local"])
        y["status"]=("bypass" if not active else "invalid" if invalid else
                     "unstable" if unstable else "eligible")
        for mode in ("","floor_","every_"):
            if y["status"]=="eligible":
                single_name="one_every" if mode=="every_" else "one"
                full_name="full_every" if mode=="every_" else "full"
                lo,hi=("extra_min","extra_max") if mode=="every_" else ("extra_lo","extra_hi")
                out=classify(y["local2" if mode=="floor_" else "local"],
                             y[single_name],y[full_name],y[lo],y[hi])
                assert set(out)==set(CATEGORIES)
                if n==1:
                    assert not out["reversed"] and not out["accumulated"] and y["extra_pp"]==0
                y.update({mode+k:v for k,v in out.items()})
        yield y


def totals(records):
    for _,group in by(records,("study","url")).items():
        q=group[0]
        sample=[x for x in group if x["status"]=="eligible"]
        out={key:q[key] for key in ("study","pr","url","frame","model_source","development","admitted","outside_harm")}
        out["n"]=len(group)
        for status in ("eligible","bypass","invalid","unstable"):
            out[status]=sum(x["status"]==status for x in group)
        assert sum(out[k] for k in ("eligible","bypass","invalid","unstable"))==out["n"]
        for name in ("local","local2","one","full"):
            for value in (*DIRECTIONS,"other","inside","unresolved"):
                out[name+"_"+value]=sum(x[name]==value for x in sample)
        for mode in ("","floor_","every_"):
            for key in CATEGORIES:
                out[mode+key]=sum(x[mode+key] for x in sample)
        yield out


def report(root=RESULTS, dest=ROOT):
    links=development(dest)
    base={join(x["study"],x,x["arm"]):x for x in read(dest/"model_baselines.csv")}
    records=[]
    for study,count in COUNTS.items():
        files=sorted(p for p in (root/study).glob("*.jsonl.gz") if not p.name.startswith("mixed-"))
        effects_by_study=list(effects(study,files,links,base))
        assert len(effects_by_study)==count
        records.extend(effects_by_study)
    summary=list(totals(records))
    assert len(summary)==14 and len(set(x["url"] for x in records))==13
    assert sum(x["n"]>1 for x in records)==245
    write_csv(dest/"transfer_settings.csv",records)
    write_csv(dest/"transfer_summary.csv",summary)


if __name__=="__main__":
    report()
