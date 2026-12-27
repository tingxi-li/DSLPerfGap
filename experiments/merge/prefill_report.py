"""Relate prefill intervention measurements to the actual launched binaries."""
from statistics import mean,geometric_mean

from .build import RESULTS
from .graph_report import ROOT, STUDIES,by,checks_table,extract,process,confirm
from .stats import data,pair,write_csv

DIMS=("heads","kv_heads","d","length","chunk")
NAME="prefill"


def grid(log,compiled,smoke=False):
    assert log[1]["smoke"]==smoke
    measures=[x for x in log if x["kind"] in ("static","check","time")]
    groups=by(measures,DIMS)
    assert smoke or len(groups)==72
    for keys,items in groups.items():
        cfg=dict(zip(DIMS,keys))
        launches={r["arm"]:r["compiled"] for r in items if r["kind"]=="static"}
        checks={r["arm"]:r for r in items if r["kind"]=="check"}
        times=[x for x in items if x["kind"]=="time"]
        assert len(launches)==12 and checks.keys()==launches.keys()
        assert sorted(x["prep"] for x in times)==["evict","repeat"]
        assert launches["aa"]==launches["old"]
        info={}
        for arm,trace in launches.items():
            c=checks[arm]
            for i,rec in enumerate(trace):
                assert rec["regs"]==rec["registers"]
                compiled.append(dict(**cfg,run=c["run"],arm=arm,ordinal=i,**rec))
            first=trace[0]
            ref=c["reference"]
            info[arm]=dict(valid=int(c["passed"]),exact=int(c["exact"]),relative=ref["rel_l2"],
                           strict=int(ref["finite"] and ref["rel_l2"]<=.001),
                           **{k:first[k] for k in ("regs","stack","ldl","stl","kernel","warps",
                                                     "spills","shared","instructions","cubin","BLOCK_M",
                                                     "num_unroll_cache")})
        for x in times:
            assert x["samples"].keys()==launches.keys()
            assert len(x["order"])==31 and all(sorted(s)==sorted(launches) for s in x["order"])
            samples=x["samples"]
            for arm in launches:
                if arm=="old":
                    continue
                value=pair(samples["old"],samples[arm])
                detail=pair(samples[arm],samples["new"])
                row=dict(**info[arm])
                row["valid"]=int(row["valid"] and info["old"]["valid"])
                yield dict(**cfg,run=x["run"],prep=x["prep"],arm=arm,**row,**value,
                           old_cubin=info["old"]["cubin"],old_regs=info["old"]["regs"],
                           old_spills=info["old"]["spills"],old_stack=info["old"]["stack"],
                           old_ldl=info["old"]["ldl"],old_stl=info["old"]["stl"],
                           old_kernel=info["old"]["kernel"],new_over_arm=detail["ratio"],
                           new_over_arm_lo=detail["lo"],new_over_arm_hi=detail["hi"],
                           valid_new=int(info["new"]["valid"]),aa=pair(samples["old"],samples["aa"])["ratio"])


def combine(rows):
    fields=(*DIMS,"prep","arm")
    for names,cells in by(rows,fields).items():
        a,b,c=cells
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        detail=dict(zip(fields,names))
        same_code=all(a["old_cubin"]==x["old_cubin"] and a["cubin"]==x["cubin"] for x in cells)
        ok=all(x["valid"] for x in cells)
        comparable=ok and all(x["valid_new"] for x in cells)
        for k in ("old_spills","old_regs","old_stack","old_ldl","old_stl","old_kernel",
                  "regs","spills","stack","ldl","stl","kernel","warps","shared",
                  "instructions","BLOCK_M","num_unroll_cache"):
            detail[k]=b[k]
        lo=min(b["lo"],c["lo"])
        hi=max(b["hi"],c["hi"])
        yield dict(**detail,valid=int(ok),exact=int(all(x["exact"] for x in cells)),
                   strict=int(all(x["strict"] for x in cells)),
                   worst_relative=max(x["relative"] for x in cells),same_code=int(same_code),
                   old_us=mean((b["old_us"],c["old_us"])),new_us=mean((b["new_us"],c["new_us"])),
                   ratio=geometric_mean((b["ratio"],c["ratio"])),lo=lo,hi=hi,
                   harm=int(ok and lo>1.2),gain=int(ok and hi<=1/1.1),aa=max(abs(b["aa"]-1),abs(c["aa"]-1)),
                   valid_new=int(comparable),new_over_arm=geometric_mean([b["new_over_arm"],c["new_over_arm"]]),
                   new_over_arm_lo=min(b["new_over_arm_lo"],c["new_over_arm_lo"]),
                   new_over_arm_hi=max(b["new_over_arm_hi"],c["new_over_arm_hi"]))


def report(root=RESULTS,dest=ROOT):
    rows,static=[],[]
    STUDIES[NAME]=("pr","model","length","chunk")
    requests,scores,traces=[],[],[]
    for i in range(3):
        rows.extend(grid(data(root/NAME/f"grid-{i}.jsonl.gz"),static))
        for model in ("q25_3","tiny"):
            log=data(root/NAME/f"{model}-{i}.jsonl.gz")
            primary=data(root/"kv_history"/f"{model}-{i}.jsonl.gz")
            assert log[2]["documents"]==primary[2]["documents"]
            extract(NAME,log,requests,scores,traces)
    findings=list(combine(rows))
    runs=list(process(requests,NAME))
    full=list(confirm(runs,NAME))
    checks=list(checks_table(scores,NAME))
    assert len(findings)==72*11*2 and len(full)==6*6
    for suffix,table in [("runs",rows),("static",static),("grid",findings),("requests",requests),
                         ("models",runs),("full",full),("checks",checks)]:
        write_csv(dest/f"prefill_{suffix}.csv",table)
    return findings,full


if __name__=="__main__":
    local,full=report()
    print(len(local),sum(not r["valid"] for r in local))
    for row in full:
        if row["model"]=="q25_3":
            print(row["chunk"],row["arm"],row["valid"],row["material"],row["ratio"])
