"""Post-hoc discrepancy audit. It never changes the strict identity gate."""
import argparse
from pathlib import Path

from .build import HERE, RESULTS
from .ci_router import FILES, check, call, upstream
from .stats import data, write_csv


def detail(x, k, op):
    import torch
    with torch.inference_mode():
        out={a:f(x,k) for a,f in op.items()}
        info=check(x,k,out)
        old,new=(out[a][1].long() for a in ("old","new"))
        diff=(old!=new)
        rows=diff.any(-1)
        swaps=old.sort(-1).values.ne(new.sort(-1).values).any(-1)
        src=x[rows]
        m=old[rows]
        n=new[rows]
        p=x.softmax(-1)[rows]
        q=src.double().softmax(-1)
        different=m!=n
        def gap(a):
            return (a.gather(1,m)-a.gather(1,n)).abs()[different]
        def values(a):
            return [] if not a.numel() else [float(v) for v in a]
        return dict(**info,rows=int(rows.sum()),sets=int(swaps.sum()),
                    choices=int(diff.sum()),logit_gaps=values(gap(src)),
                    fp32_gaps=values(gap(p)),fp64_gaps=values(gap(q)),
                    indexes=rows.nonzero().view(-1).cpu().tolist())


def run():
    import torch
    from experiments.pilot.common import session,telemetry
    meta,hashes,fn,cases,ci=upstream()
    with session(RESULTS/"router_checks"/"ids.jsonl.gz",9412,
                 [str(HERE/s) for s in [*FILES,"router_ties.py","ROUTER_CHECKS.md"]]) as log:
        op={a:call(fn,side) for a,side in [("old","before"),("new","after")]}
        log.write("configuration",hashes=hashes,metadata=meta)
        for r in (0,1,2):
            raw=data(RESULTS/"ci_router"/f"router-{r}.jsonl.gz")
            assert raw[1]["hashes"]==hashes
            for row in raw:
                if row["kind"]!="check" or row["experts"]!=512:
                    continue
                i=row["index"]
                seed=raw[0]["seed"]+i
                n,d,k=cases[i]
                assert (n,d,k)==(row["tokens"],row["experts"],row["k"])
                torch.manual_seed(seed)
                x=torch.randn((n,d),device="cuda",dtype=torch.float32)
                stats=detail(x,k,op)
                matched=all(stats[t]==row[t] for t in ("valid","same_ids","weights","checks"))
                log.write("check",index=i,run=r,seed=seed,tokens=n,experts=d,k=k,matched=matched,
                          original=row["valid"],**stats,hw=telemetry())


def report(dest):
    cases=[r for r in data(RESULTS/"router_checks"/"ids.jsonl.gz") if r["kind"]=="check"]
    rows=[{k:v for k,v in x.items() if k not in ("hw","checks","s","kind")} for x in cases]
    assert len(rows)==120 and len({(x["run"],x["index"]) for x in rows})==120
    write_csv(dest/"router_discrepancies.csv",rows)
    print({k:sum(x[k] for x in rows) for k in ("matched","rows","sets","choices","tokens")})
    for x in rows:
        if not x["matched"] or x["rows"]:
            print(x)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--report",action="store_true")
    p.add_argument("--dest",type=Path,default=RESULTS/"tables")
    args=p.parse_args()
    if not args.report:
        run()
    report(args.dest)
