"""Audit all LightLLM inputs, gates, matched reversals, and frozen test budgets."""
from hashlib import sha256
from itertools import combinations
from math import fsum, isfinite, sqrt

from . import light_decisions as dec
from . import light_design as d
from . import neighbors_budget as menu
from .audit import source, sha
from .build import RESULTS
from .graph_report import ROOT, by
from .light_frame import FRAME,HERE,read,LEDGER,MANIFEST,INDEX
from .light_suite import check
from .stats import data, write_csv, flatten_hw


def cluster(p):
    return "paired" if p in d.MAIN else "approximate"


def check_source():
    ledger=read(LEDGER)
    info=read(INDEX)
    src=read(MANIFEST)
    assert len(ledger)==47 and len(info)==12 and len(src)==48
    scoped={int(t["pr"]):t for t in ledger if t["decision"]!="other title"}
    assert {int(t["pr"]) for t in info}==set(scoped)
    for r in info:
        p=int(r["pr"])
        assert r["merge"]==scoped[p]["merge"] and r["url"]==scoped[p]["url"]
        if p in FRAME:
            assert scoped[p]["decision"]==cluster(p)
            q=[x for x in src if int(x["pr"])==p]
            assert set(x["side"] for x in q)=={"old","new"}
            for s in q:
                if s["side"]=="old":
                    assert s["sha"]==scoped[p]["parent"]
                else:
                    assert s["sha"]==r["merge"] and s["crosscheck"]==r["tip"]
    for line in (HERE/"light_protocol.sha256").read_text().splitlines():
        digest,name=line.split()
        assert source(name,digest),name


def signature(nodes,fields):
    tokens=sorted(d.encode([n.get(k) for k in fields]) for n in nodes)
    return sha256(d.encode(tokens).encode()).hexdigest()


def profile(setup,p):
    assert setup["pack"]==d.PACK[p]
    nodes=setup["nodes"]
    assert set(nodes)==set(dec.ARMS)
    keys=("kind","kernel","block","grid","shared")
    assert signature(nodes["old"],keys)==signature(nodes["aa"],keys)
    out={}
    for arm,v in nodes.items():
        assert setup["packed"][arm]==len(v)*d.PACK[p]
        assert any(n["kind"]==0 for n in v)
        assert all(n["kind"] or (not n["status"] and n["kernel"]) for n in v)
        if arm=="aa":
            continue
        out[arm+"_launches"]=sum(x["kind"]==0 for x in v)
        out[arm+"_names"]=signature(v,keys[:2])
        out[arm+"_config"]=signature(v,keys)
        out[arm+"_geometry"]=d.encode(sorted([n["grid"],n["block"],n["shared"]] for n in v if not n["kind"]))
    return out


def read_one(folder,p,r):
    failed=check(folder,p,r)
    file=folder/f"{p}-{r}.jsonl.gz"
    raw=data(file)
    cfg=raw[0]
    assert all(source(name,hash_) for name,hash_ in cfg["digest"].items())
    assert all(u["s"]<=v["s"] for u,v in zip(raw,raw[1:]))
    all_hw=list(flatten_hw(raw))
    assert all(t["other"]==0 for t in all_hw)
    grouped=by(raw[2:-2],["pos","index"])
    tasks=d.schedule(p,r)
    assert len(grouped)==len(tasks)
    stats=[]
    extra=[]
    quality=[]
    for pos,t in enumerate(tasks):
        idx=t["index"]
        group=grouped[pos,idx]
        assert all(g["pr"]==p and g["run"]==r for g in group)
        assert group[0]["kind"]=="open_input" and group[-1]["kind"]=="close_input"
        valid=idx not in failed
        checks=[g for g in group if g["kind"]=="check"]
        assert valid==all(g["valid"] for g in checks)
        errors=[]
        for c in checks:
            assert set(c["tests"])==set(dec.ARMS)
            assert c["valid"]==(c["intact"] and all(z["valid"] for z in c["tests"].values()))
            for detail in c["tests"].values():
                errors.extend(v for k,v in detail.items() if k.endswith("_error"))
        quality.extend(errors)
        prdata=dict(pr=p,index=idx,run=r,pos=pos)
        measures=[x for x in group if x["kind"]=="time"]
        legacy=[x for x in group if x["kind"]=="published"]
        features={}
        if valid:
            case,=[g for g in group if g["kind"]=="case"]
            setup,=[g for g in group if g["kind"]=="setup"]
            mode=setup["order"]
            assert sorted(mode)==sorted(d.DIRECTIONS)
            assert [c["stage"] for c in checks]==["initial","before_graph","before_packed",*["after_"+x for x in mode]]
            assert [x["phase"] for x in measures]==([] if r==3 else mode)
            features=profile(setup,p)
            for label in ("shapes","strides","alignment","dtype"):
                features[label]=d.encode(case[label])
            assert bool(legacy)==(p in (1675,1676,1853,1854) and r==0 and t["source"]=="public")
            if legacy:
                x,=legacy
                assert x["pack"]==d.PACK[p] and x["replays"]==50
                n=14 if p<=1676 else 11
                assert x["order"]==[["old","new"] if i%2==0 else ["new","old"] for i in range(n)]
                assert all(len(v)==n and all(isfinite(z) and z>0 for z in v) for v in x["samples"].values())
                extra.append(dict(pr=p,index=idx,**dec.author(x)))
        if r==3:
            continue
        for phase in d.DIRECTIONS:
            row=dict(**prdata,phase=phase,valid=int(valid),cost=group[-1]["cost"],
                     checks=len(checks),max_error=max(errors,default=0),**features)
            if valid:
                x,=[z for z in measures if z["phase"]==phase]
                assert x["prep"]==dict(graph="evict",packed="repeat",eager="sync")[phase]
                assert x.get("pack",1)==(d.PACK[p] if phase=="packed" else 1)
                assert x["inner"]==1 and len(x["order"])==31 and x["wall_s"]>0
                assert all(sorted(a)==sorted(dec.ARMS) for a in x["order"])
                assert set(x["samples"])==set(dec.ARMS)
                row.update(**dec.measure(x),position=mode.index(phase),wall=x["wall_s"])
            stats.append(row)
    record=dict(pr=p,run=r,smoke=int(r==3),n=len(tasks),invalid=len(failed),file_sha=sha(file),
                max_error=max(quality,default=0),duration=raw[-2]["s"],other=max(h["other"] for h in all_hw),
                temp=max(h["temp"] for h in all_hw),sm_min=min(h["sm"] for h in all_hw),sm_max=max(h["sm"] for h in all_hw),
                mem_min=min(h["mem"] for h in all_hw),mem_max=max(h["mem"] for h in all_hw),
                gpu=cfg["gpu"],torch=cfg["packages"]["torch"],cuda=cfg["cuda"],triton=cfg["packages"]["triton"])
    return record,stats,extra


def effects(grid,measure):
    organized=by(measure,("pr","index","phase"))
    assert len(organized)==len(grid)*3
    for t in grid:
        p=t["pr"]
        for phase in d.DIRECTIONS:
            rows=sorted(organized[p,t["index"],phase],key=lambda x:x["run"])
            result=dec.outcome(rows)
            out=dict(**t,phase=phase,sample=cluster(p),**result)
            if result["valid"]:
                for side in ("old","new"):
                    for name in ("launches","names","config","geometry"):
                        key=side+"_"+name
                        out[key]=rows[0][key] if all(q[key]==rows[0][key] for q in rows) else ""
            yield out


def published(inputs,extra):
    priors={(t["pr"],t["index"]):t for t in extra}
    assert len(priors)==len(extra)==13
    table={(x["pr"],x["index"],x["phase"]):x for x in inputs if x["source"]=="public"}
    for t in d.printed():
        p=t["pr"]
        i=t["index"]
        row=dict(**t,printed=float(t["before_us"])/float(t["after_us"]))
        row.update(priors.get((p,i),{}))
        for phase in d.DIRECTIONS:
            record=table[p,i,phase]
            row.update({phase+"_"+name:record.get(name,"") for name in ("ratio0","ratio","lo","hi","status")})
        yield row


def links(inputs):
    index={(x["pr"],x["index"],x["phase"]):x for x in inputs}
    src={(x["pr"],x["index"]):float(x["before_us"])/float(x["after_us"]) for x in d.printed()}
    for p in FRAME:
        _,proposals=d.construct(p)
        edges=by([t for t in proposals if t["status"]=="test"],["index","target"])
        for (i,j),choices in sorted(edges.items()):
            c=choices[0]
            assert all((x["axis"],x["start"],x["value"])==(c["axis"],c["start"],c["value"]) for x in choices)
            actions=[x["action"] for x in choices]
            unit=int(bool(set(actions)&{"minus","plus"}))
            for phase in d.DIRECTIONS:
                a=index[p,i,phase]
                b=index[p,j,phase]
                assert a["source"]=="public" and b["source"]!="public"
                eligible=int(src[p,i]>=1.10)
                out=dict(pr=p,phase=phase,origin=i,target=j,axis=c["axis"],before=c["start"],after=c["value"],
                         actions=" ".join(actions),unit=unit,source=b["source"],printed=src[p,i],
                         confirmed=a["gain"],loss=b["loss"],reversal=eligible*a["gain"]*b["loss"],
                         plus2=eligible*a["gain"]*b["plus2"],joint=eligible*a["joint_gain"]*b["joint_loss"])
                for z,label in ((a,"public"),(b,"test")):
                    out.update({label+"_"+k:z.get(k,"") for k in ("ratio","delta","lo","hi","status")})
                for key in ("old_names","new_names","old_config","new_config"):
                    out[key+"_change"]=int(a[key]!=b[key]) if a.get(key) and b.get(key) else ""
                yield out


def gate(p,phase,measure,printed):
    paper=dec.estimate([t["before_us"] for t in printed],[t["after_us"] for t in printed])
    source={t["index"] for t in printed}
    tests={}
    for r in (0,1,2):
        selected=[x for x in measure if x["index"] in source and x["run"]==r]
        assert len(selected)==len(source)
        for ref in dec.REF:
            tests[r,ref]=dec.panel(selected,ref)
    primary=tests[0,"old"]
    observed=[t for t in printed if "author_speed" in t]
    mimic=dec.estimate([str(t["author_old"]) for t in observed],[str(t["author_new"]) for t in observed]) if observed else {}
    return dict(pr=p,phase=phase,sample=cluster(p),public=len(printed),printed_speed=paper["speed"],
                printed_worst=paper["worst"],printed_pass=paper["passed"],
                local_speed=primary["speed"],local_worst=primary["worst"],local_pass=primary["passed"],
                admit=primary["passed"]*paper["passed"],repeat=paper["passed"]*int(all(x["passed"] for x in tests.values())),
                mimic_speed=mimic.get("speed",""),mimic_pass=mimic.get("passed",""))


def panels(inputs,measure,pub,linked):
    runs=by(measure,("pr","phase"))
    perf=by(inputs,("pr","phase"))
    paired=by(linked,("pr","phase"))
    for p in FRAME:
        included=None
        for phase in d.DIRECTIONS:
            k=(p,phase)
            cohort=[x for x in pub if x["pr"]==p]
            rows=perf[k]
            public=[x for x in rows if x["source"]=="public"]
            extras=[x for x in rows if x["source"]!="public"]
            tests=paired[k]
            t=gate(p,phase,runs[k],cohort)
            if phase=="graph":
                included=t["admit"]
            t.update(primary_admission=included,additional=len(extras),public_gain=sum(x["gain"] for x in public),
                     public_loss=sum(x["loss"] for x in public),first_pass_s=fsum(x["cost"] for x in extras),
                     unstable=sum(x["status"]=="unstable" for x in extras))
            for subset,group in (("",extras),("integer_",[x for x in extras if x["source"]=="integer"]),
                                 ("control_",[x for x in extras if x["source"]=="control"])):
                t[subset+"n"]=len(group)
                for name in ("valid","alarm","loss","gain","joint_loss","joint_gain","plus2","joint_plus2","located"):
                    t[subset+name]=sum(x[name] for x in group)
            for label in ("reversal","plus2","joint"):
                hits=[x for x in tests if x[label]]
                t["link_"+label]=len(hits)
                t["target_"+label]=len({x["target"] for x in hits})
                t["unit_"+label]=len({x["target"] for x in hits if x["unit"]})
            yield t


def contrasts(inputs):
    indexed=by(inputs,("pr","index"))
    for (p,i),rows in sorted(indexed.items()):
        summary={t["phase"]:t for t in rows}
        for a,b in combinations(d.DIRECTIONS,2):
            u,v=summary[a],summary[b]
            out=dict(pr=p,index=i,source=u["source"],sample=u["sample"],first=a,second=b,
                     eligible=u["stable"]*v["stable"],
                     reversed=u["loss"]*v["gain"]+u["gain"]*v["loss"],
                     joint=u["joint_loss"]*v["joint_gain"]+u["joint_gain"]*v["joint_loss"])
            for label,t in (("first",u),("second",v)):
                for k in ("status","ratio","delta","lo","hi"):
                    out[label+"_"+k]=t.get(k,"")
            yield out


def test_cost(p,rows,summary):
    orders,novel=d.schedules(p)
    values={t["index"]:(t["alarm"],t["loss"],t["cost"]) for t in rows}
    n=len(values)
    assert n==summary["additional"] and all(set(v)==set(values) for v in orders.values())
    harm=int(summary["loss"]>0)
    possible=int(summary["located"]>0)
    sample=cluster(p)
    result=menu.timed(values,p)
    for rule in menu.METHODS:
        if rule!="uniform":
            seq=orders[rule]
            prefix=menu.trace(seq,values,float("inf"))
        for kind,levels in menu.BINS:
            for k in levels:
                random=rule=="uniform"
                if random:
                    z=menu.exact(list(values.values()),k) if kind=="count" else result[k]
                    start=last=""
                else:
                    z=menu.stop(prefix,harm,kind,k)
                    start=seq[0]
                    last=seq[z["tests"]-1] if z["alarm"] else ""
                menu.ensure(z,harm,n)
                draws=menu.TRIALS if random and kind=="seconds" else 0
                se=sqrt(z["located"]*(1-z["located"])/(draws-1)) if draws else 0.
                assert z["located"]<=possible
                yield dict(pr=p,admit=summary["primary_admission"],n=n,harm=harm,possible=possible,sample=sample,
                           unseen=novel,policy=rule,kind=kind,limit=k,draws=draws,start=start,first=last,
                           mc_se=se,**z)


def overall(rows):
    fields=("sample","policy","kind","limit")
    for key,part in by(rows,fields).items():
        assert len({x["pr"] for x in part})==len(part)==(5 if key[0]=="paired" else 1)
        prs=[t for t in part if t["admit"]]
        row=dict(zip(fields,key,strict=True))
        row.update(changes=len(part),admitted=len(prs),draws=part[0]["draws"])
        for name in ("n","harm","possible",*menu.MEASURES):
            row[name]=fsum(x[name] for x in prs)
        row["mc_se"]=sqrt(fsum(x["mc_se"]**2 for x in prs))
        row["locate_miss"]=row["harm"]-row["located"]
        for label in ("located","hit","unsupported"):
            lo,hi=menu.poisson_binomial([x[label] for x in prs])
            row[label+"_lo"]=lo
            row[label+"_hi"]=hi
        row["mean_s"]=row["seconds"]/len(prs) if prs else ""
        row["mean_tests"]=row["tests"]/len(prs) if prs else ""
        yield row


def analyze(grid,stats,extra):
    inputs=list(effects(grid,stats))
    pub=list(published(inputs,extra))
    linked=list(links(inputs))
    panel=list(panels(inputs,stats,pub,linked))
    groups=by([t for t in inputs if t["phase"]=="graph" and t["source"]!="public"],("pr",))
    budgets=[t for m in panel if m["phase"]=="graph" for t in test_cost(m["pr"],groups[m["pr"],],m)]
    totals=list(overall(budgets))
    assert len(inputs)==1224 and len(pub)==17 and len(panel)==18
    assert len(totals)==160 and len(budgets)==480
    return dict(inputs=inputs,public=pub,links=linked,panels=panel,modes=list(contrasts(inputs)),
                budget_prs=budgets,budgets=totals)


def main(root=RESULTS,dest=ROOT):
    check_source()
    grid=d.check()
    coverage=[]
    samples=[]
    published_rows=[]
    for r in (3,0,1,2):
        folder=(root.parent/"attempts/light_preflight" if r==3 else root/"light")
        for p in FRAME:
            record,measure,extra=read_one(folder,p,r)
            if r==3:
                assert not record["invalid"] and not measure and not extra
            coverage.append(record)
            samples.extend(measure)
            published_rows.extend(extra)
    assert len(samples)==408*3*3 and len(coverage)==24
    result=dict(coverage=coverage,process=samples,**analyze(grid,samples,published_rows))
    for key,rows in result.items():
        write_csv(dest/f"light_{key}.csv",rows)
    for t in result["panels"]:
        if t["phase"]=="graph":
            print(t["pr"],t["sample"],"gate",t["admit"],"adverse",t["loss"],"of",t["n"],
                  "reversals",t["target_reversal"],"with 2us",t["target_plus2"])


if __name__=="__main__":
    main()
