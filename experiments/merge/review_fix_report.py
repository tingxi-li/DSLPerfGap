"""Compare draft, grid-only repair and final proposal in the same historical setting."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from .build import RESULTS
from .graph_report import ROOT,by
from .review_fix_check import PAIRS,parse
from .review_fix_design import ARMS,BLOCKS,CASES,PHASES
from .stats import write_csv


def preflight(folder):
    checks,time,matched=parse(folder,0,True)
    assert not time and len(matched)==len(CASES)==31 and len(checks)==len(ARMS)*31
    print("Review preflight",len(checks),"passes",sum(v["valid"] for v in checks))
    print("Changed",dict(Counter(v["arm"] for v in checks if v["changed"])))
    if not all(v["valid"] for v in checks):
        for v in checks:
            if not v["valid"]:
                print(v["case"],v["arm"],v["reference_bad"],v["reference_max"],v["old_max"])
        raise ValueError("Preflight requires review")


def classify(rows):
    assert {t["run"] for t in rows}=={0,1,2}
    verify=[v for v in rows if v["run"]!=0]
    lo=min(v["lo"] for v in verify)
    hi=max(v["hi"] for v in verify)
    d_lo=min(v["delta_lo"] for v in verify)
    d_hi=max(v["delta_hi"] for v in verify)
    values={}
    for k in ("ratio","old_us","new_us","delta"):
        values[k]=median(r[k] for r in rows)
    return dict(**values,lo=lo,hi=hi,delta_lo=d_lo,delta_hi=d_hi,loss=int(lo>1.2),
                plus2=int(lo>1.2 and d_lo>2.),gain=int(hi<1/1.1),
                within5=int(1/1.05<=lo<=hi<=1.05),safe20=int(hi<=1.2))


def summarize(checks,measurements):
    groups=by(measurements,("case","phase","contrast"))
    status=by(checks,("case",))
    for case in CASES:
        name=case.key
        g=status[name,]
        assert len(g)==15 and {t["run"] for t in g}=={0,1,2}
        assert len({t["sm"] for t in g})==1
        plans={}
        for a in ARMS:
            data=[v for v in g if v["arm"]==a]
            assert len(data)==3 and len({t["output"] for t in data})==1
            for k in ("grid","programs","with_work","threads1","threads2","smem1","smem2","live","cap","requested","changed"):
                assert len({t[k] for t in data})==1
            plans[a]=data[0]
        draft=plans["draft"]
        full=plans["fixed"]
        valid=all(t["valid"] for t in g)
        base=dict(case=name,batch=case.batch,length=case.length,mode=case.mode,mla=int(case.mla),
                  valid=int(valid),requested=full["requested"],cap=full["cap"],live=full["live"],
                  draft_grid=draft["grid"],final_grid=full["grid"],
                  draft_programs=draft["programs"],final_programs=full["programs"],
                  draft_busy=draft["with_work"],final_busy=full["with_work"],
                  draft_changed=draft["changed"],fixed_changed=full["changed"],
                  grid_changed_vs_draft=plans["grid"]["draft_changed"],
                  same_partials=int(all(t["old_partials"] for t in g)))
        for phase in PHASES:
            for word in ("draft","grid","merge","joint","fixed","aa"):
                out=dict(**base,phase=phase,contrast=word)
                if valid:
                    v=groups[name,phase,word]
                    assert len(v)==3
                    extra=groups.get((name,phase,word+"_copy"),[])
                    assert len(extra)==(3 if word in ("draft","fixed") else 0)
                    out.update(classify(v+extra))
                    # Columns for primary base (copy only used for interval envelope).
                    out.update({k:median(t[k] for t in v) for k in ("ratio","old_us","new_us","delta")})
                    for t in v:
                        out[f'ratio{t["run"]}']=t["ratio"]
                yield out


def recovery(contrasts):
    for (case,phase),group in by(contrasts,("case","phase")).items():
        by_test={v["contrast"]:v for v in group}
        assert len(group)==len(by_test)==6
        d=by_test["draft"]
        out=dict(case=case,phase=phase,mode=d["mode"],mla=d["mla"],length=d["length"],
                 batch=d["batch"],valid=d["valid"])
        if d["valid"]:
            f=by_test["fixed"]
            out.update(draft_loss=d["loss"],draft_plus2=d["plus2"],draft_gain=d["gain"],
                       fixed_loss=f["loss"],fixed_plus2=f["plus2"],fixed_gain=f["gain"],
                       recovered=int(d["loss"] and f["safe20"]),
                       near=int(d["loss"] and f["within5"]),
                       emerged=int(f["loss"] and d["safe20"]),
                       grid_gain=by_test["grid"]["gain"],grid_loss=by_test["grid"]["loss"],
                       merge_gain=by_test["merge"]["gain"],merge_loss=by_test["merge"]["loss"],
                       aa_loss=by_test["aa"]["loss"],aa_gain=by_test["aa"]["gain"])
        yield out


def main(root=RESULTS,dest=ROOT):
    chk=[]
    timing=[]
    matches=[]
    for r in range(3):
        q,t,i=parse(root/"review_fix",r)
        chk.extend(q)
        timing.extend(t)
        matches.append(i)
    assert matches[0]==matches[1]==matches[2]
    assert len(chk)==3*len(CASES)*len(ARMS)
    assert len(timing)==sum(v["valid"] for v in chk)//len(ARMS)*len(PHASES)*len(PAIRS)
    cases=list(summarize(chk,timing))
    recovered=list(recovery(cases))
    write_csv(dest/"review_fix_checks.csv",chk)
    write_csv(dest/"review_fix_runs.csv",timing)
    write_csv(dest/"review_fix_cases.csv",cases)
    write_csv(dest/"review_fix_recovery.csv",recovered)
    for (mode,phase,mla),g in by(recovered,("mode","phase","mla")).items():
        active=[v for v in g if v["valid"]]
        print(mode,phase,mla,len(active),"/",len(g),
              *(sum(t[k]for t in active) for k in ("draft_loss","fixed_loss","recovered","near","aa_loss")))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--smoke",type=Path)
    o=a.parse_args()
    if o.smoke:
        preflight(o.smoke)
    else:
        main()
