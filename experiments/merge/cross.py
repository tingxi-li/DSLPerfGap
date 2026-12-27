"""Additional controlled inputs between the nearest observed gain and each loss."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

from experiments.pilot.assets import REV,digest
from . import cohort,fg_bench,native_bench
from .build import CACHE,ENTRIES,HERE,RESULTS,setup
from .cross_design import VALID
from .design import read

FILES=("CROSS.md","cross.py","cross_inputs.csv","cross_design.csv","cross_pairs.csv",
       "cross_design.py","match.py","MATCH.md","locked.sh")
RUNNERS={"cohort":cohort,"history":fg_bench,"native":native_bench}


def grid():
    cases=defaultdict(list)
    for x in read(VALID):
        v=cases[x["dataset"]]
        assert int(x["index"])==len(v)
        v.append(x)
    return cases


def schedule(key,r):
    seed=930_000_000 + 100_000*r + sorted(grid()).index(key)*1000
    rows=grid()[key]
    random.Random(seed+549).shuffle(rows)
    return seed,rows


def release_case(infra,cell):
    """Restore dataclass dtypes rather than passing string-valued torch types."""
    import torch
    raw=json.loads(cell["params"])
    if str(raw.get("dtype","")).startswith("torch."):
        raw["dtype"]=getattr(torch,raw["dtype"].split(".")[1])
    if "seq_lens" in raw:
        raw["seq_lens"]=[tuple(v) for v in raw["seq_lens"]]
    orig=cell["original"]
    label="cross_"+cell["index"] if not orig else infra.FULL_WORKLOADS[int(orig)].name
    wl=infra.Workload(name=label,**raw)
    observed=asdict(wl)
    observed.pop("name")
    assert json.dumps(observed,sort_keys=True,default=str,separators=(",",":"))==cell["params"]
    if orig:
        assert asdict(wl)==asdict(infra.FULL_WORKLOADS[int(orig)]), (cell,asdict(wl))
    if cell["id"]=="106":
        bn,bk=infra._get_moe_wna16_cuda_block_config(
            wl.m*wl.topk,wl.k,wl.n,wl.n,wl.group_size,wl.topk,min(16,wl.m))
        # N uses a ceiling grid and an offset guard after the load barrier.
        assert 0<bn<=1024 and wl.k%bk==0 and bk%wl.group_size==0
    return wl


def preflight():
    from experiments.pilot.common import load_py
    for key,rows in grid().items():
        if rows[0]["study"]!="cohort":
            continue
        idx=int(rows[0]["id"])
        base=ENTRIES/read(HERE/"frame.csv")[idx]["entry"]
        infra=load_py("cross_"+key,base/"infra.py")
        for row in rows:
            release_case(infra,row)
        print(key,len(rows),"dataclass inputs")


def load(run,arm,idx):
    if arm=="cohort":
        from experiments.pilot.external import WORKER_REV
        base=ENTRIES/read(HERE/"frame.csv")[idx]["entry"]
        meta=dict(rev=REV,harness=WORKER_REV,upstream={f.name:digest(f) for f in base.glob("*.py")})
        tasks=cohort.load_case(idx)
        assert not tasks[-1]
        return meta,tasks,None
    if arm=="history":
        assert os.environ["GEMS_VENDOR"]=="nvidia"
        meta=fg_bench.history()[idx]
        src={}
        for k in run.order(fg_bench.SIDES):
            side=fg_bench.SIDES[k]
            src[k]=fg_bench.Revision(meta,side,CACHE/"fg"/meta[side])
        return meta,src,None
    assert arm=="native"
    src,binaries={},{}
    for k in run.order(fg_bench.SIDES):
        rev=fg_bench.SIDES[k]
        so=Path((native_bench.ROOT/f"nx_{idx}_{rev}"/"so.txt").read_text().strip())
        binaries[k]=digest(so)
        src[k]=SimpleNamespace(mod=native_bench.load_one(idx,rev),selected=nullcontext)
    return dict(versions=native_bench.records()[idx],binaries=binaries),src,native_bench.make


def worker(key,r,path):
    seed,rows=schedule(key,r)
    arm,i=rows[0]["study"],int(rows[0]["id"])
    if arm=="cohort":
        setup(i)
    import torch
    from experiments.pilot.common import session,sync_time,telemetry
    files=[str(HERE/f) for f in dict.fromkeys(RUNNERS[arm].FILES+FILES)]
    if arm=="cohort":
        files.append("external.py")
    with session(path,seed,files) as run,torch.cuda.stream(torch.cuda.default_stream()):
        run.tags=dict(batch="cross",dataset=key,id=i,run=r)
        run.write("task",clocks=[int(os.environ[k]) for k in ("SM_MHZ","MEM_MHZ")],
                  schedule=[int(x["index"]) for x in rows])
        meta,src,adapter=load(run,arm,i)
        run.write("loaded",source=meta,hw=telemetry())
        torch.cuda.reset_peak_memory_stats()
        for x in rows:
            j=int(x["index"])
            run.tags.update(index=j)
            print(key,r,j,x["params"],flush=True)
            start=sync_time()
            try:
                if arm=="cohort":
                    cohort.measure(run,src,release_case(src[1],x),seed)
                else:
                    fg_bench.measure(run,i,json.loads(x["params"]),seed,src,adapter=adapter)
            except Exception:
                issue=fg_bench.trace()
                print("FAIL",key,j,issue,flush=True)
                run.write("failed",error=issue)
            gc.collect()
            torch.cuda.empty_cache()
            run.write("cost",elapsed_s=sync_time()-start,allocated=torch.cuda.max_memory_allocated(),
                      hw=telemetry())
            torch.cuda.reset_peak_memory_stats()


def jobs():
    for r in range(3):
        keys=sorted(grid())
        random.Random(30580+r).shuffle(keys)
        for key in keys:
            yield key,r


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--only",choices=sorted(grid()),nargs="+")
    p.add_argument("--run",type=int,nargs="+",default=[0,1,2],choices=range(3))
    p.add_argument("--worker",action="store_true")
    opt=p.parse_args()
    if opt.preflight:
        return preflight()
    if opt.worker:
        assert opt.only and len(opt.only)==len(opt.run)==1
    errors=[]
    for key,r in jobs():
        if (opt.only and key not in opt.only) or r not in opt.run:
            continue
        out=RESULTS/"cross"/f"{key}-{r}.jsonl.gz"
        if cohort.completed(out):
            continue
        if opt.worker:
            worker(key,r,out)
            return
        cmd=[sys.executable,"-u","-m","experiments.merge.cross","--worker","--only",key,"--run",str(r)]
        status=subprocess.run(cmd)
        if status.returncode or not cohort.completed(out):
            errors.append((key,r,status.returncode))
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    main()
