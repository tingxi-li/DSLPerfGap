"""Separate assigned rows and padding at the last step of Softmax."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean,median
from experiments.pilot.vision_assets import CORPUS_HASH
from .bias_check import check_time
from .bias_design import weights
from .build import RESULTS
from .flat_catalog import VERSION
from .framework_check import check_result,validate_manifest
from .graph_report import by,ROOT
from .shift_design import sites
from .soft_pad_build import manifest
from .soft_pad_design import (PRS,SITE,MODEL,CONTROLS,TYPES,SOURCE,MARKS,EXTRA,PHASES,TERMS,EARLY,
                              images,seed,commands,verify_nodes,arms)
from .stats import data,lower_rank,write_csv
from .topk_switch_report import stable,divide,precise
from .tail_order_report import label

FAMILY=2*5*2*2*2*(len(TERMS)*3+1)
RANK=lower_rank(31,FAMILY)
assert FAMILY==2000 and RANK==5


def verify(r,folder,root=RESULTS):
    log=data(folder/f"{MODEL}-{r}.jsonl.gz")
    env,h,actual=log[:3]
    assert env["seed"]==seed(r)
    assert h["kind"]=="model" and h["model"]==MODEL and h["run"]==r
    assert h["smoke"]==(r==3) and h["ids"]==images(r)
    assert h["corpus"]==CORPUS_HASH and h["timm"]==VERSION and h["weights"]==weights(MODEL)
    assert h["controls"]==manifest(root) and h["libraries"]==validate_manifest(root)
    assert log[-2]["kind"]=="complete"
    assert actual["kind"]=="observed" and actual["logits"]==actual["repeat"]
    assert actual["sites"]==[s["site"] for s in sites(MODEL)]
    measurements=actual["description"]
    assert set(measurements)==set(SOURCE)
    assert measurements["native"]["input"]==actual["tensors"][str(SITE)]["operand"]
    assert measurements["off"]["input"]==actual["tensors"][str(SITE)]["before"]
    seen=set()
    body=iter(log[3:-2])
    for _ in PRS:
        setup=next(body)
        p=setup["pr"]
        assert p in PRS and p not in seen and setup["kind"]=="setup" and setup["run"]==r
        assert setup["controls"]=={k:list(v) for k,v in CONTROLS.items()} and setup["params"]["pr"]==p
        verify_nodes(p,setup["nodes"],setup["wide"])
        seen.add(p)
        cert=[]
        ready=[]
        for __ in SOURCE:
            q=next(body)
            assert q["kind"]=="quality" and q["pr"]==p
            s=q["score"]
            m=measurements[s]
            assert m["size"]==9216*144
            hsh=q["outputs"]
            checks=q["checks"]
            assert set(hsh)==set(arms(p))==set(checks)
            good=check_result(setup["params"],checks,setup["nodes"])
            dist=all(v["checks"]["y"]["distribution"] for v in checks.values())
            assert hsh["old"]==hsh["aa"]
            assert q["exact"]==all(hsh[a]==hsh["new"] for a in ("paddiv",EARLY) if a in hsh)
            assert q["passed"]==bool(good and dist and q["exact"] and all(q["stable"].values()))
            assert (q["reciprocal_diff"]==0)==(hsh["new"]==hsh["padmul"])
            left,right=(q["mark"][k] for k in TYPES)
            assert left==right and set(left)==set(MARKS)
            a,b=left["left"],left["right"]
            assert a["right"]==0 and b["left"]==0 and b["right"]==EXTRA
            assert b["diff"]==m["tiny"]
            assert (a["changed"]==m["mask"])==(a["diff"]==0)
            if s=="flat":
                assert m["tiny"]==a["left"]==0
            if q["passed"]:
                ready.append(s)
            cert.append(dict(pr=p,run=r,score=s,valid=int(q["passed"]),image=actual["image"],
                             **m,probe=a["left"],outside=b["right"],diff=a["diff"],exact=int(q["exact"]),
                             stable=int(all(q["stable"].values())),distribution=int(dist),
                             reciprocal_diff=q["reciprocal_diff"],**hsh))
        assert {x["score"] for x in cert}==set(SOURCE)
        timed={}
        phases=[]
        names=[key+"_graph" for key,param in commands(p).items() if param[0] in ready]
        for __ in PHASES:
            if r!=3 and names:
                q=next(body)
                assert q["pr"]==p
                phase=q["phase"]
                refs=check_time(q,names,phase,PHASES[phase],1,31)
                timed[phase]={key.removesuffix("_graph"):z for key,z in refs.items()}
            q=next(body)
            assert q["kind"]=="after" and q["pr"]==p and q["safe"] and q["verified"]==len(names)
            if timed:
                assert phase==q["phase"]
            phases.append(q["phase"])
        assert sorted(phases)==sorted(PHASES)
        finish=next(body)
        assert finish["kind"]=="finish" and finish["verified"]==sorted(ready)
        yield p,cert,timed
    assert not list(body)


def designs(p):
    yield from product((*TYPES,"interaction"),TERMS)
    if p==31821:
        yield EARLY,"split"


def block(p,r,phase,series):
    for s in SOURCE:
        if s+"_old_kk" not in series:
            continue
        def values(a,k="kk"):
            return series[f"{s}_{a}_{k}"]
        ok=stable(values("aa"),values("old"))
        parts={}
        for a,name in designs(p):
            metrics={}
            if a==EARLY:
                x,y=values(EARLY),values("new")
                samples=precise(x,y)
            elif a=="interaction":
                samples=divide(parts[TYPES[0],name],parts[TYPES[1],name])
            else:
                i,j,*rest=TERMS[name]
                if rest:
                    # bb * aa / (ba * ab)
                    x,y=values(a,i),values(a,rest[0])
                    samples=divide(precise(x,y),precise(values(a,rest[1]),values(a,j)))
                else:
                    x,y=values(a,i),values(a,j)
                    samples=precise(x,y)
                parts[a,name]=samples
            if a!="interaction" and name!="coupling":
                metrics.update(value_us=median(x),base_us=median(y))
            z=sorted(map(float,samples))
            yield dict(pr=p,run=r,phase=phase,score=s,arm=a,term=name,stable=ok,
                       ratio=z[15],lo=z[10],hi=z[20],lower=z[RANK-1],upper=z[-RANK],
                       old_us=median(values("old")),new_us=median(values("new")),**metrics)


def aggregate(obs,checks):
    pool=by(obs,("pr","phase","score","arm","term"))
    trials=by(checks,("pr","score"))
    for p,ph,s in product(PRS,PHASES,SOURCE):
        for a,k in designs(p):
            row=dict(pr=p,phase=ph,score=s,arm=a,term=k)
            items=trials[p,s]
            assert len(items)==3
            if not all(q["valid"] for q in items):
                yield dict(**row,valid=0,label="invalid",strict="invalid")
                continue
            group=sorted(pool[p,ph,s,a,k],key=lambda t:t["run"])
            assert [t["run"] for t in group]==[0,1,2]
            c,d=group[1:]
            ok=int(c["stable"] and d["stable"])
            pts={j:mean((c[j],d[j])) for j in c if j=="ratio" or j.endswith("_us")}
            u={j:(min if j in ("lo","lower") else max)(c[j],d[j]) for j in ("lo","hi","lower","upper")}
            main=label("relative",ok,u["lo"],u["hi"])
            strict=label("relative",ok,u["lower"],u["upper"])
            assert strict in ("unresolved",main)
            yield dict(**row,valid=1,stable=ok,label=main,strict=strict,screen=group[0]["ratio"],**pts,**u)


def main(root=RESULTS,dest=ROOT):
    checks=[]
    samples=[]
    for r in range(3):
        for p,results,timed in verify(r,root/"soft_pad",root):
            checks.extend(results)
            for phase,q in timed.items():
                samples.extend(block(p,r,phase,q))
    cells=list(aggregate(samples,checks))
    assert len(cells)==490 and len(checks)==30
    for key,table in dict(checks=checks,runs=samples,effects=cells).items():
        write_csv(dest/f"soft_pad_{key}.csv",table)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--run",default=3,type=int)
    a=cli.parse_args()
    if a.folder:
        z=[v for _,cert,_ in verify(a.run,a.folder) for v in cert]
        print("valid",sum(t["valid"] for t in z),"of",len(z),"predicate disagreements",sum(t["diff"] for t in z))
        assert all(t["valid"] for t in z)
    else:
        main()
