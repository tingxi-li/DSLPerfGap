"""Reproduce the actual CI grid and test RMSNorm's copy guard."""
import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import geometric_mean, mean

from .build import CACHE, HERE, RESULTS
from .design import read
from .stats import data, pair, write_csv

FILES = ("ci_pitch.py", "ci_rms.csv", "FIELD.md", "ci_11370.csv", "gems_loader.py",
         "snapshots.py", "fg_ops.py", "fg_bench.py", "history.csv", "graph_nodes.py",
         "locked.sh")


def grid():
    for i, r in enumerate(read(HERE/"ci_rms.csv")):
        yield dict(index=i, rows=int(r["rows"]), width=int(r["width"]), pitch=int(r["pitch"]),
                   ci=float(r["ci_speedup"]))
    for j, w in enumerate((4095, 4096, 4097)):
        for k, p in enumerate((0, 1, 64)):
            yield dict(index=4+3*j+k, rows=128, width=w, pitch=w+p, ci=None)


def workload(run, versions, case):
    import torch
    import triton
    from .fg_bench import compare
    from .graph_nodes import node_types
    from experiments.pilot.common import telemetry
    m, w, p = (case[k] for k in ("rows", "width", "pitch"))
    x = torch.randn((m, p), device="cuda", dtype=torch.bfloat16)[:, :w]
    weight = torch.randn(w, device=x.device, dtype=x.dtype)
    ref = (x.float()*(x.float().square().mean(-1,keepdim=True)+1e-5).rsqrt()*weight.float()).bfloat16()

    def invoke(arm):
        source = versions["old" if arm in ("aa","old") else "new"]
        return source.mod.rms_norm(x.contiguous() if arm=="compact" else x, (w,), weight)

    def via(arm):
        with versions["old" if arm in ("aa","old") else "new"].selected():
            return invoke(arm)

    estimates, nodes, checks = {}, {}, {}
    order = run.order(("old","new","compact"))
    parent = via("old")

    def verify(y):
        return {"ref":compare(y,ref), "parent":compare(y,parent)}

    for arm in order:
        source = versions["old" if arm=="old" else "new"]
        with source.selected():
            fn = partial(invoke, arm)
            checks[arm+"_pre"] = verify(fn())
            estimates[arm] = 1e3 * triton.testing.do_bench(
                fn, warmup=1000, rep=100, return_mode="median")
            checks[arm+"_post"] = verify(fn())
            nodes[arm] = node_types(fn)
    graphs = run.capture({k:partial(via,k) for k in ("aa","old","new","compact")}, "pitched")
    for k,(call,out) in graphs.items():
        call()
        checks[k+"_replay"] = verify(out)
    ok = all(x["passed"] for check in checks.values() for x in check.values())
    run.write("check", valid=ok, checks=checks, estimates=estimates, kinds=nodes, order=order,
              hw=telemetry())
    for regime in run.order(("evict", "repeat")):
        run.bench({k:g[0] for k,g in graphs.items()}, "pitched", blocks=31, prep=regime, valid=ok)


def main(args):
    import torch
    from .gems_loader import Revision
    from .snapshots import history
    from experiments.pilot.common import session, telemetry
    seed = 889003+args.run*100000
    path = args.out/f"rms-{args.run}.jsonl.gz"
    with torch.inference_mode(), session(path, seed, [str(HERE/f) for f in FILES]) as run:
        row = history()[11370]
        versions = {arm:Revision(row, side, CACHE/"fg"/row[side])
                    for arm,side in (("old","before"),("new","after"))}
        run.write("configuration", metadata=row, run=args.run)
        for case in run.order(list(grid())):
            run.tags = dict(run=args.run, **case)
            workload(run, versions, case)
            print("done", run.tags, flush=True)
        run.write("complete", hw=telemetry())


def report(root=RESULTS, dest=RESULTS/"tables"):
    results,by = [],defaultdict(list)
    for i in range(3):
        log=data(root/"ci_pitch"/f"rms-{i}.jsonl.gz")
        assert log[1]["metadata"]["after"].startswith("a05513e4")
        for case in grid():
            rec=[r for r in log if r.get("index")==case["index"]]
            row, = [r for r in rec if r["kind"]=="check"]
            assert all(row[k]==v for k,v in case.items())
            exact = all(c["parent"]["exact"] for c in row["checks"].values())
            info=dict(**case,run=i,valid=int(row["valid"]),exact=int(exact),
                      **{arm+"_nodes":types.count(0) for arm,types in row["kinds"].items()})
            assert all(t==0 for a in row["kinds"].values() for t in a)
            modes={"api":row["estimates"]}
            for r in rec:
                if r["kind"]=="time":
                    assert len(r["order"])==31 and all(sorted(a)==["aa","compact","new","old"] for a in r["order"])
                    modes[r["prep"]]=r["samples"]
            assert len(modes)==3
            for mode,s in modes.items():
                for base in ("compact","old"):
                    if mode=="api":
                        value=dict(ratio=s["new"]/s[base],old_us=s[base],new_us=s["new"])
                    else:
                        value=pair(s[base],s["new"])
                        value.update(aa=pair(s["old"],s["aa"])["ratio"])
                    result=dict(**info,mode=mode,base=base,**value)
                    results.append(result)
                    by[case["index"],mode,base].append(result)
    summary=[]
    for (idx,mode,base),cells in by.items():
        a,b,c=cells
        assert [x["run"] for x in cells]==[0,1,2]
        valid=all(x["valid"] for x in cells)
        info={k:a[k] for k in ("index","rows","width","pitch","ci","mode","base","old_nodes",
                                 "new_nodes","compact_nodes")}
        assert all(x[k]==v for x in cells for k,v in info.items())
        info.update(valid=int(valid),exact=int(all(x["exact"] for x in cells)),
                    speedup0=1/a["ratio"],speedup1=1/b["ratio"],speedup2=1/c["ratio"],
                    speedup=1/geometric_mean([b["ratio"],c["ratio"]]),
                    old_us=mean([b["old_us"],c["old_us"]]),new_us=mean([b["new_us"],c["new_us"]]))
        if mode!="api":
            info.update(lower_speedup=1/max(b["hi"],c["hi"]),upper_speedup=1/min(b["lo"],c["lo"]),
                        aa=max(abs(b["aa"]-1),abs(c["aa"]-1)))
        summary.append(info)
    assert len(results)==234 and len(summary)==78
    write_csv(dest/"pitch_runs.csv",results)
    write_csv(dest/"pitch_cases.csv",summary)
    for row in summary:
        if row["mode"]=="api":
            print(row["index"],row["valid"],row["base"],row["ci"],round(row["speedup"],3))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,choices=(0,1,2))
    p.add_argument("--out",type=Path,default=RESULTS/"ci_pitch")
    p.add_argument("--report",action="store_true")
    args=p.parse_args()
    if args.report:
        report()
    else:
        assert args.run is not None
        main(args)
