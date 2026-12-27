"""T2. Verify paired direct and graph predecessor experiments in frames I and J."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from .build import HERE,RESULTS
from .design import read
from .graph_report import ROOT,by
from .ort_preflight import check_manifest,validate
from .preceding_inputs_design import PHASE,SIZES,STUDIES,draw,initial,ordering,params,sequence
from .predecessor_check import timer
from .predecessor_design import BODY,NATURAL,TARGETS,conditions,ident
from .predecessor_report import ID,counts,merge,movement,screen,summary
from .predecessor_stats import (REGIMES,collect,combine,intervened,precursors,runs)
from .stats import data,lower_rank,write_csv

TOTAL=sum(SIZES.values())
FAMILY=TOTAL*len(TARGETS)*2*2*2
assert (TOTAL,FAMILY,lower_rank(31,FAMILY))==(459,14688,4)


def original(root,study,r,config):
    lookup={}
    if study=="ort":
        raw=data(root/"ort"/f"ort-{r}.jsonl.gz")
        assert raw[1]["builds"]==config["builds"]==check_manifest(root)
        lookup=by(raw[2:-2],("pr","index"))
    else:
        assert set(config["builds"])==set(map(str,config["versions"]))
        for p in config["versions"]:
            raw=data(root/"ggml"/f"{p}-{r}.jsonl.gz")
            assert raw[1]["build"]==config["builds"][str(p)]
            lookup.update(by(raw[2:-2],("pr","index")))
    return lookup


def verify_case(study,q,r,prior,case,setup):
    assert case["params"]==params(study,q) and case["draw"]==draw(study,q,r)
    assert prior[-1]["kind"]=="finish" and prior[-1]["valid"]
    meta,=[z for z in prior if z["kind"]=="setup"]
    timed,=[z for z in prior if z["kind"]=="time" and z["phase"]==PHASE[study]]
    assert setup["allocated"]>0 and len(case["info"]["input"])==64 and case["info"]["numel"]>0
    if study=="ort":
        assert case["params"]==prior[0]["params"] and case["draw"]==prior[0]["input_seed"]
        assert case["info"]["input_prefix"]==meta["input_prefix"]
        assert case["info"]["numel"]==q["size"]
        validate(q,meta["nodes"])
        assert set(setup["nodes"])==set(BODY)
        def ordered(u):
            return sorted(json.dumps(z,sort_keys=True) for z in u)
        for k,h in BODY.items():
            assert ordered(setup["nodes"][k])==ordered(meta["nodes"][h])
    else:
        assert not setup["nodes"] and meta["dtype"]==case["info"]["dtype"]
        assert all(meta[k]==q[k] for k in ("rows","width","stride")) and q["stratum"]==meta["path"]
        assert all(z["numel"]==case["info"]["numel"] for z in prior if z["kind"]=="check")
    return timed


def quality(row):
    v=row["checks"]
    assert set(v)=={ident(p,k) for p,k in conditions()}
    assert all(w["wrong"]>=0 for w in v.values())
    ok=row["intact"] and row["agree"] and all(t["wrong"]==0 for t in v.values())
    assert ok==row["valid"]
    return ok


def parse(root,folder,study,r,checks,smoke=False):
    raw=data(folder/f"{study}-{r}.jsonl.gz")
    for f in ("PRECEDING_INPUTS.md","preceding_inputs.py","preceding_inputs_design.py",
              "PREDECESSOR.md","predecessor.py","predecessor_design.py"):
        assert raw[0]["digest"][f]==sha256((HERE/f).read_bytes()).hexdigest()
    cfg=raw[1]
    assert raw[0]["seed"]==initial(study,r)
    assert cfg["kind"]=="configuration" and (cfg["source"],cfg["run"],cfg["smoke"])==(study,r,smoke)
    jobs=sequence(study,r)
    assert cfg["versions"]==sorted({q["pr"] for q in jobs})
    sources=original(root,study,r,cfg)
    parts=by(raw[2:-2],("position",))
    assert list(parts)==[(j,) for j in range(len(jobs))]
    invalid=[]
    for j,q in enumerate(jobs):
        part=parts[j,]
        p,i=q["pr"],q["index"]
        key=dict(pr=p,index=i,run=r,position=j)
        assert all(all(item[k]==v for k,v in key.items()) for item in part)
        c,setup,before=part[:3]
        after,end=part[-2:]
        order,phases,plan=ordering(q,r)
        assert (c["capture"],c["phases"])==(order,phases)
        baseline=verify_case(study,q,r,sources[p,i],c,setup)
        assert before["stage"]=="before" and after["stage"]=="after"
        pre,post=quality(before),quality(after)
        ok=pre and post
        counted=pre and not smoke
        assert [t["kind"] for t in part]==["case","setup","check"]+(["time"]*4 if counted else [])+["check","finish"]
        assert end["valid"]==ok and end["elapsed"]>0
        if not ok:
            invalid.append([p,i])
        tags=dict(study=study,**key,op=q["op"],dev=q["dev"],ip=0)
        checks.append(dict(**tags,valid=int(ok),graph=int(study=="ort"),tests=2*len(list(conditions())),
                           phase=PHASE[study],extra=int(len(baseline["samples"])>3),
                           draw=c["draw"],input=c["info"]["input"],allocated=setup["allocated"],
                           wall_s=end["elapsed"]))
        if smoke:
            continue
        records={"original":baseline}
        if counted:
            for ph,t in zip(phases,part[3:-2],strict=True):
                timer(t,ph,plan[ph])
                if ok:
                    records[ph]=t
        yield tags,records
    assert (raw[-2]["kind"],raw[-2]["n"],raw[-2]["invalid"])==("complete",SIZES[study],invalid)


def preflight(folder):
    for study in STUDIES:
        checks=[]
        assert not list(parse(RESULTS,folder,study,0,checks,True))
        assert len(checks)==SIZES[study]
        print(study,len(checks),"cases",sum(z["tests"] for z in checks),
              "checks",sum(not q["valid"] for q in checks),"invalid")


def original_match(dest,panels):
    for study in STUDIES:
        role="anchor" if study=="ggml" else "dev"
        saved={int(t["pr"]):t for t in read(dest/f"{study}_gates.csv")
               if t.get("phase",PHASE[study])==PHASE[study] and t["gate"]==role}
        for t in panels:
            if t["study"]==study and t["phase"]=="original":
                prior=saved[t["pr"]]
                assert t["complete"]==int(prior["complete"])==1
                assert t["anchor"]==int(prior["primary"])
                assert t["repeat"]==int(prior.get("repeated",prior.get("stable")))
                assert t["harmed"]==int(prior["harmful_inputs"])


def main(root=RESULTS,dest=ROOT):
    checks,records,arms,history=[],[],[],[]
    for study in STUDIES:
        for r in range(3):
            for tags,observations in parse(root,root/"preceding_inputs",study,r,checks):
                records.extend(runs(tags,observations,FAMILY))
                arms.extend(intervened(tags,observations,FAMILY))
                for ph in ("original",*NATURAL):
                    if ph in observations:
                        history.extend(dict(**tags,phase=ph,**z) for z in precursors(observations[ph]))
    assert len(checks)==TOTAL*3 and len(records)==len(checks)*len(REGIMES)
    assert len(arms)==len(checks)*len(TARGETS)
    assert sum(t["extra"] for t in checks)==54*3
    cells=list(merge(records,(*ID,"phase"),collect,"pair"))
    targets=list(merge(arms,(*ID,"side","target"),collect,"target"))
    sides=list(merge(targets,(*ID,"side"),combine))
    shifts=list(movement(cells))
    panels=list(screen(cells))
    assert len(panels)==27*len(REGIMES) and len(sides)==len(shifts)==2*TOTAL
    original_match(dest,panels)
    groups=("all",*STUDIES)
    for name,t in (("checks",checks),("runs",records),("pairs",cells),("strata",history),("targets",arms),
                   ("target_cells",targets),("effects",sides),("shifts",shifts),("panels",panels),
                   ("decisions",list(summary(panels,groups))),("counts",list(counts(sides,shifts,groups)))):
        write_csv(dest/f"preceding_inputs_{name}.csv",t)
        print(name,len(t))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args=cli.parse_args()
    preflight(args.smoke) if args.smoke else main()
