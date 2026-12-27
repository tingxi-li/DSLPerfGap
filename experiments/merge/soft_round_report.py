"""Validate the late numerator intervention and classify paired changes at fixed code."""
from argparse import ArgumentParser
from collections import Counter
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
from .soft_round_build import manifest
from .soft_round_code import verify as verify_static
from .soft_round_design import (PRS,SITE,MODEL,ARMS,HISTORY,TYPES,PHASES,BASE,LEVELS,SOURCE,
                                images,seed,commands,verify_nodes)
from .stats import data,lower_rank,write_csv
from .topk_switch_report import stable,divide,precise
from .tail_order_report import label

FAMILY=2*5*2*2*2*3*(len(LEVELS)-1)
RANK=lower_rank(31,FAMILY)
assert RANK==4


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
    body=iter(log[3:-2])
    seen=set()
    for _ in PRS:
        setup=next(body)
        p=setup["pr"]
        assert p in PRS and p not in seen and setup["kind"]=="setup" and setup["run"]==r
        assert setup["levels"]==LEVELS and setup["params"]["pr"]==p
        seen.add(p)
        verify_nodes(p,setup["nodes"])
        cert=[]
        ready=[]
        for __ in SOURCE:
            q=next(body)
            assert q["kind"]=="quality" and q["pr"]==p
            score=q["score"]
            h0=measurements[score]
            assert h0["size"]==9216*144
            kind=q["checks"]
            assert set(kind)==set(ARMS) and set(q["outputs"])==set(ARMS)
            good=check_result(setup["params"],kind,setup["nodes"])
            good=good and all(z["checks"]["y"]["distribution"] for z in kind.values())
            assert q["outputs"]["old"]==q["outputs"]["aa"]
            assert q["exact"]==(q["outputs"]["new"]==q["outputs"]["rounddiv"])
            assert q["passed"]==bool(good and q["exact"] and all(q["stable"].values()))
            left,right=(q["mark"][k] for k in TYPES)
            assert left==right and (left["disagree"]==0)==(left["mask"]==h0["mask"])
            assert (q["reciprocal_diff"]==0)==(q["outputs"]["new"]==q["outputs"]["roundmul"])
            if score=="flat":
                assert left["count"]==h0["tiny"]==0
            if q["passed"]:
                ready.append(score)
            cert.append(dict(pr=p,run=r,score=score,valid=int(q["passed"]),image=actual["image"],
                             **h0,probe=left["count"],diff=left["disagree"],exact=int(q["exact"]),
                             stable=int(all(q["stable"].values())),reciprocal_diff=q["reciprocal_diff"],
                             **q["outputs"]))
        assert {x["score"] for x in cert}==set(SOURCE)
        timed={}
        phases=[]
        names=[key+"_graph" for key,param in commands().items() if param[0] in ready]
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


def block(p,r,phase,series):
    for s in SOURCE:
        def vals(a,k="keep"):
            return series[f"{s}_{a}_{k}"]
        if f"{s}_old_keep" not in series:
            continue
        good=stable(vals("aa"),vals("old"))
        for q in LEVELS:
            pair={a:precise(vals(a,q),vals(a,BASE)) for a in TYPES}
            for code,x in dict(**pair,interaction=divide(pair["rounddiv"],pair["roundmul"])).items():
                z=sorted(map(float,x))
                t=dict(pr=p,run=r,phase=phase,score=s,arm=code,level=q,stable=good,
                       ratio=z[15],lo=z[10],hi=z[20],lower=z[RANK-1],upper=z[-RANK])
                if code!="interaction":
                    t.update(value_us=median(vals(code,q)),base_us=median(vals(code,BASE)),
                             **{a+"_us":median(vals(a)) for a in HISTORY})
                yield t


def classify(obs,checks):
    pool=by(obs,("pr","phase","score","arm","level"))
    trials=by(checks,("pr","score"))
    for p,phase,s,a,q in product(PRS,PHASES,SOURCE,(*TYPES,"interaction"),LEVELS):
        key=p,phase,s,a,q
        row=dict(pr=p,phase=phase,score=s,arm=a,level=q)
        items=trials[p,s]
        assert len(items)==3
        if not all(t["valid"] for t in items):
            yield dict(**row,valid=0,label="invalid",strict="invalid")
            continue
        source=sorted(pool[key],key=lambda t:t["run"])
        assert [t["run"] for t in source]==[0,1,2]
        c,d=source[1:]
        valid=int(c["stable"] and d["stable"])
        metrics={k:mean((c[k],d[k])) for k in c if k=="ratio" or k.endswith("_us")}
        u={k:(min if k in ("lo","lower") else max)(c[k],d[k]) for k in ("lo","hi","lower","upper")}
        verdict=label("relative",valid,u["lo"],u["hi"])
        strict=label("relative",valid,u["lower"],u["upper"])
        assert strict in ("unresolved",verdict)
        yield dict(**row,valid=1,stable=valid,label=verdict,strict=strict,screen=source[0]["ratio"],**metrics,**u)


def main(root=RESULTS,dest=ROOT):
    code=verify_static(root)
    checks=[]
    samples=[]
    for r in range(3):
        for p,results,timed in verify(r,root/"soft_round",root):
            checks.extend(results)
            for phase,q in timed.items():
                samples.extend(block(p,r,phase,q))
    cells=list(classify(samples,checks))
    assert len(cells)==2*2*5*3*19 and len(checks)==30
    for key,table in dict(checks=checks,runs=samples,effects=cells,code=code).items():
        write_csv(dest/f"soft_round_{key}.csv",table)
    print("native",Counter(t["label"] for t in cells if t["level"]=="140" and t["score"]=="native"))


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
