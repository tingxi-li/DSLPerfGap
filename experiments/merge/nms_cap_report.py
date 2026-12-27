"""CPU audit of #8925 on the new images, factor invariants and within-image contrasts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .build import RESULTS
from .graph_report import by
from .nms_cap_plan import (
    CELLS, FULL_ARMS, HIGH, LOCAL_ARMS, LOW, MODEL, N_IMAGES, PR, Q, SCOPES, SITES, THRESHOLD,
    differences, images, num_effects, phase, requests, seed, settings)
from .nms_cases import FULL, LOCAL
from .nms_detector_report import active, fields, order, paired, ready
from .nms_validate import details, passed, path_info, phase_records, source
from .stats import lower_rank, write_csv

KEY = ("cap","phase","scope")
ALL_TESTS = num_effects()+len(list(differences()))
TAILS = 4*ALL_TESTS


def check_design(info):
    """Identical input coordinates and retained multiplicities when stipulated."""
    assert set(info) == {phase(cell) for cell in CELLS}
    original = info["rpn"]
    base = original["sizes"]
    assert original["threshold"] == .7
    unique = {k:{} for k in ("boxes","scores","labels")}
    for cell in CELLS:
        item = info[phase(cell)]
        assert (item["n"],item["threshold"])==(original["n"],original["threshold"])
        for k, factor in zip(unique,cell,strict=True):
            assert unique[k].setdefault(factor,item[k])==item[k]
        if cell[2] in ("actual","shuffled"):
            assert item["sizes"] == base
        else:
            assert item["nclasses"] == {"five":5,"ten":10,"eighty":80}[cell[2]]
        if cell[0]=="public":
            assert item["invalid_area"]==0
        if cell[1]=="actual":
            assert item["ties"]==original["ties"]
    for k,v in unique.items():
        assert len(set(v.values()))==len(v), k
    # The same 80-way draw is coarsened to 10 and 5 buckets, without redrawing.
    def hist(factor):
        return info[phase(("actual","actual",factor))]["sizes"]
    for f,width in (("five",16),("ten",8)):
        eighty = hist("eighty")
        assert hist(f) == [sum(eighty[i:i+width]) for i in range(0,80,width)]


def site(block, tag, p, factors, out, smoke):
    mark, = [t for t in block if t["kind"]=="site" and t["phase"]==p]
    info, paths = mark["info"], mark["paths"]
    details(info,paths,LOCAL_ARMS)
    assert info["threshold"]==(.5 if p=="roi" else .7)
    assert info["n"]>0
    checks, mem, time = phase_records(block,p,LOCAL_ARMS,3 if smoke else LOCAL,1,1 if smoke else 3,info)
    ok = {arm:passed(info,paths,checks,arm) for arm in LOCAL_ARMS}
    tags = dict(**tag,phase=p)
    a,b,c = factors
    names = dict(coords=a,confidence=b,groups=c)
    out["calls"].append(dict(**tags,**names,**{k:v for k,v in info.items() if k!="sizes"},
                             sizes="|".join(map(str,info["sizes"]))))
    for arm in LOCAL_ARMS:
        out["arms"].append(dict(**tags,arm=arm,valid=int(ok[arm]),peak_bytes=mem[arm],
                                exact=int(all(v[arm]["exact"] for v in checks)),
                                same_set=int(all(v[arm]["same_set"] for v in checks)),
                                median_us=median(time["samples"][arm]),
                                **(path_info(paths,arm) if arm!="stock" else {})))
    touched = int(active(info,paths,Q.old,Q.new))
    assert touched == int(5000 < info["n"] <= 25000)
    out["requests"].append(dict(**tags,scope="site",**names,n=info["n"],nclasses=info["nclasses"],
                                kept=info["kept"],fraction=info["kept"]/info["n"],
                                occupancy=info["occupancy"],ties=info["ties"],nonpositive=info["invalid_area"],
                                old_path=paths[Q.old]["path"],new_path=paths[Q.new]["path"],
                                active=touched,valid=int(ready(ok,Q)),**paired(time["samples"],Q)))
    return info,ok,touched


def audit(block, image, tag, out, smoke):
    cap = tag["cap"]
    head = block[0]
    assert all(q["cap"]==cap and q["slot"]==tag["slot"] for q in block)
    assert head["image"]==image and head["params"]==dict(threshold=THRESHOLD,cap=cap)
    assert head["shape"]==[3,int(image["height"]),int(image["width"])]
    detections = head["output"]["boxes"][0]
    assert head["output"] == dict(boxes=[detections,4],labels=[detections],scores=[detections])
    bank = settings(cap)
    assert Counter(q["phase"] for q in block if q["kind"]=="time")==Counter((*bank,"full"))
    assert Counter(q["phase"] for q in block if q["kind"]=="site")==Counter(tuple(bank))
    calls = {p:site(block,tag,p,cell,out,smoke) for p,cell in bank.items()}
    if cap==HIGH:
        check_design({p:v[0] for p,v in calls.items() if p!="roi"})
    repeats, warm = (3,1) if smoke else (FULL,2)
    checks, mem, time = phase_records(block,"full",tuple(FULL_ARMS),repeats,1,warm)
    bindings, = [t for t in block if t["kind"]=="bindings"]
    assert bindings["total"]==len(FULL_ARMS)*(1+repeats+warm)*len(SITES)
    ok = {}
    for arm, plan in FULL_ARMS.items():
        full_ok, direct, original, same = True, True, True, True
        for check in checks:
            row = check[arm]
            assert set(row["fields"])==set(head["output"])
            assert row["final"]==all(row["fields"].values())
            assert row["exact"]==(row["final"] and all(t["inputs"] and t["exact"] for t in row["sites"]))
            if row["final"]:
                assert row["detections"]==detections
            for p,q in zip(SITES,row["sites"],strict=True):
                if q["inputs"]:
                    assert q["boxes"]==calls[p][0]["n"]
                if q["exact"]:
                    assert q["same_set"] and q["kept"]==calls[p][0]["kept"]
                original &= q["inputs"]
                same &= q["same_set"]
            full_ok &= row["final"]
            direct &= row["exact"]
        replay = all(calls[p][1][label] for p,label in zip(SITES,plan,strict=True))
        ok[arm] = direct and replay
        out["arms"].append(dict(**tag,phase="full",arm=arm,valid=int(ok[arm]),peak_bytes=mem[arm],
                                median_us=median(time["samples"][arm]),exact=int(direct),same_set=int(same),
                                replay=int(replay),inputs=int(original),final=int(full_ok)))
    out["images"].append(dict(**tag,threshold=THRESHOLD,tensor=head["tensor"],detections=detections,
                              rpn=calls["rpn"][0]["n"],roi=calls["roi"][0]["n"],
                              stock_us=median(time["samples"]["stock"])))
    for scope, spec in SCOPES.items():
        positions = SITES if scope=="all" else (scope,)
        out["requests"].append(dict(**tag,phase="full",scope=scope,
                                    n=sum(calls[p][0]["n"] for p in positions),
                                    active=int(any(calls[p][2] for p in positions)),
                                    valid=int(ready(ok,spec)),**paired(time["samples"],spec)))


def collect(root, smoke=False, runs=None):
    images()
    out = {key:[] for key in ("images","arms","calls","requests")}
    runs = range(1 if smoke else 3) if runs is None else runs
    for r in runs:
        tag = dict(model=MODEL,run=r)
        blocks = source(root/f"{MODEL}-{r}.jsonl.gz",dict(**tag,smoke=smoke),seed(r))
        for (image,cap),block in zip(requests(r,smoke),blocks,strict=True):
            tags = dict(**tag,pr=PR,cap=cap,slot=int(image["slot"]),image_id=int(image["image_id"]))
            audit(block,image,tags,out,smoke)
        print("Audited",MODEL,r,len(blocks),flush=True)
    for rows in by(out["images"],("slot",)).values():
        assert len(rows)==2 and {q["cap"] for q in rows}=={LOW,HIGH}
        assert len({(q["tensor"],q["image_id"]) for q in rows})==1
    return out


def aa_pass(rows):
    for r in range(3):
        sub = [q for q in rows if q["run"]==r]
        assert len(sub)==12
        ratio = median(q["aa"] for q in sub)
        if rows[0]["phase"]=="full":
            if not .99 < ratio < 1.01:
                return False
        elif not 1/1.05 <= ratio <= 1.05 and abs(median(q["aa_us"] for q in sub))>=2:
            return False
    return True


def bounds(rows):
    """Independent image units. In every process both denominators must agree."""
    assert len(rows)==len({q["slot"] for q in rows})==N_IMAGES
    values = {}
    for key in ("ratio","ratio_dup"):
        for r in range(3):
            sub = [q[key] for q in rows if q["run"]==r]
            assert len(sub)==12
            values[r,key] = order(sub,2)
    pooled = [order([q[key] for q in rows],TAILS) for key in ("ratio","ratio_dup")]
    return dict(ratio=mean(values[r,"ratio"][0] for r in range(3)),
                lo=min(t[1] for t in values.values()),hi=max(t[2] for t in values.values()),
                joint_lo=min(t[1] for t in pooled),joint_hi=max(t[2] for t in pooled),
                **{f"r{r}":values[r,"ratio"][0] for r in range(3)})


def decide(meta, local=False, contrast=False, joint=False):
    if meta["valid"]!=N_IMAGES:
        return "invalid"
    if not meta["stable"]:
        return "unstable"
    if not meta["active"]:
        return "inactive"
    lo,hi = meta["lo"],meta["hi"]
    if joint:
        lo = min(lo,meta["joint_lo"])
        hi = max(hi,meta["joint_hi"])
    if contrast:
        return "up" if lo>1 else "down" if hi<1 else "open"
    if local:
        return "loss" if lo>1.20 else "gain" if hi<=1/1.1 else "open"
    if lo>1.01:
        return "loss"
    if hi<.99:
        return "gain"
    return "bounded" if .99<=lo<=hi<=1.01 else "open"


def point(rows, name):
    return mean(median(t[name] for t in rows if t["run"]==r) for r in range(3))


def effects(grouped):
    assert len(grouped)==num_effects()
    for k,rows in sorted(grouped.items()):
        cap,p,scope = k
        h = rows[0]
        local = p!="full"
        meta = dict(cap=cap,phase=p,scope=scope,active=sum(t["active"] for t in rows),
                    valid=sum(t["valid"] for t in rows),stable=int(aa_pass(rows)),**bounds(rows),
                    **{key:point(rows,key) for key in ("old_us","new_us","delta","aa")},
                    n_lo=min(t["n"] for t in rows),n_hi=max(t["n"] for t in rows))
        if local:
            meta.update(**fields(h,("coords","confidence","groups")),
                        kept=point(rows,"kept"),fraction=point(rows,"fraction"),
                        nonpositive=sum(t["nonpositive"] for t in rows),
                        classes_lo=min(t["nclasses"] for t in rows),classes_hi=max(t["nclasses"] for t in rows),
                        old_path="|".join(sorted({t["old_path"] for t in rows})),
                        new_path="|".join(sorted({t["new_path"] for t in rows})))
        yield dict(**meta,decision=decide(meta,local),joint=decide(meta,local,joint=True))


def compare(a, b):
    """Ratio of the two PR effects, always paired on the same underlying image."""
    index = {t["slot"]:t for t in a}
    assert len(index)==len(a)==len(b)==len({t["slot"] for t in b})==N_IMAGES
    assert set(index)=={t["slot"] for t in b}
    for right in b:
        left = index[right["slot"]]
        assert (left["image_id"],left["run"])==(right["image_id"],right["run"])
        yield dict(**fields(right,("run","slot","image_id")),
                   valid=int(left["valid"] and right["valid"]),active=int(left["active"] or right["active"]),
                   **{k:right[k]/left[k] for k in ("ratio","ratio_dup")})


def contrasts(grouped):
    for dimension,x,y in differences():
        a,b = grouped[x],grouped[y]
        rows = list(compare(a,b))
        meta = dict(dimension=dimension,cap0=x[0],phase0=x[1],cap1=y[0],phase1=y[1],scope=x[2],
                    active=sum(t["active"] for t in rows),valid=sum(t["valid"] for t in rows),
                    stable=int(aa_pass(a) and aa_pass(b)),**bounds(rows))
        yield dict(**meta,decision=decide(meta,contrast=True),joint=decide(meta,contrast=True,joint=True))


def main(args):
    out = collect(args.smoke or RESULTS/"nms_cap",bool(args.smoke),[args.run] if args.run is not None else None)
    print("Exact checks",Counter(q["valid"] for q in out["arms"]))
    if args.smoke or args.run is not None:
        return
    grouped = by(out["requests"],KEY)
    out["effects"] = list(effects(grouped))
    out["contrasts"] = list(contrasts(grouped))
    assert len(out["effects"])+len(out["contrasts"])==ALL_TESTS
    print("Sensitivity order rank",lower_rank(N_IMAGES,TAILS),"of",N_IMAGES,"for",TAILS,"tails")
    for name,rows in out.items():
        write_csv(RESULTS/"tables"/f"nms_cap_{name}.csv",rows)
        print("nms_cap_"+name,len(rows))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",type=Path)
    cli.add_argument("--run",type=int,choices=range(3))
    main(cli.parse_args())
