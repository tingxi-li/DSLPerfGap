"""Execute one fresh public-first policy or one independent sweep of model call arguments."""
from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack, nullcontext
from functools import partial
import importlib
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.common import session, sync_time, telemetry
from .build import HERE, RESULTS
from .caller_menu import OFFSET, read
from .caller_order import FRAME, RULES, SWEEP, input_seed, launch_seed, task, slot, arm_seed
from .neighbors import load, evaluate, files, MODULES, validate_inputs, check_only

FIXED=[HERE/k for k in ("CALLER.md","site_origins.py","site_tiles.csv","site_filters.csv","caller_menu.py",
       "caller_calls.csv","caller_grid.csv","caller_order.py","caller_plan.csv","caller_boundaries.csv",
       "caller_ranks.csv","caller_trial.py","caller_suite.py","author_order_design.py",
       "bias_build.py","zoo_build.py","caller_protocol.sha256")]


def tile(q,device="cuda"):
    # Tile copies bits. A finite floating storage view makes the existing NaN poison usable.
    assert q["pr"]==11053 and q["op"]=="tile"
    dtype,alias={"i64":(torch.int64,torch.float64),"i32":(torch.int32,torch.float32)}[q["dtype"]]
    x=torch.randint(1,4096,q["shape"],device=device,dtype=dtype)
    return [x.view(alias)],[x.repeat(q["extra"][0]).view(alias)]


def gather(original,q,device="cuda"):
    assert q["pr"]==72225 and q["op"]=="gather"
    feed,expected,aux=original(q,device=device)
    assert feed["ids"].dtype==torch.int32
    feed["ids"]=feed["ids"].long()
    return feed,expected,aux


def variants(mod,p):
    if p==11053:
        from . import zoo_build as z
        records=[x for x in read(RESULTS/z.MANIFEST) if x["arm"] in ("old","new")]
        assert [x["arm"] for x in records]==["old","new"]
        for r in records:
            assert z.digest(z.binary(8,r["arm"]).read_bytes())==r["compiled"]
        with patch.object(mod,"library",lambda pr,side:z.binary(8,side)):
            ops={k:mod.binary.__wrapped__(p,k) for k in ("old","new")}
        return records,ops
    if p==72225:
        from . import bias_build as b
        records=b.manifest(full=True)[:2]
        return records,{k:b.load(v) for k,v in (("old","parent"),("new","landed"))}
    return [],{}


@contextmanager
def specialize(mod,q,ops):
    with ExitStack() as stack:
        if q["index"]>=OFFSET:
            p=q["pr"]
            if p==11053 and q["dtype"] in ("i32","i64"):
                stack.enter_context(patch.object(mod,"tensors",tile))
            if p==72225:
                stack.enter_context(patch.object(mod,"tensors",partial(gather,mod.tensors)))
            if p==72225 or (p==11053 and q["dtype"]=="i64"):
                stack.enter_context(patch.object(mod,"binary",lambda p,side:ops[side]))
        yield


def main(p,r,rule,path):
    assert not path.exists()
    f=FRAME[p]
    phase=validate_inputs(p)
    mod=importlib.import_module("."+MODULES[f],package=__package__)
    plan=task(p,r,rule)
    t=slot(r,rule)
    smoke=r==3
    if smoke:
        assert rule==SWEEP
    context=torch.inference_mode if f in ("FW","J") else torch.no_grad if f=="L" else nullcontext
    with context(), session(path,launch_seed(p,t),[*files(mod),*FIXED]) as run, ExitStack() as stack:
        builds,env=load(mod,stack,p)
        add,ops=variants(mod,p)
        if f=="I" and smoke:
            run.bench=partial(check_only,run)
        seed=input_seed(p,t)
        run.write("configuration",pr=p,frame=f,run=r,slot=t,smoke=smoke,n=len(plan),phase=phase,
                  rule=rule,input_seed=seed,indices=[q["index"] for q in plan],variants=add,**builds)
        failed=[]
        for j,q in enumerate(plan):
            torch.cuda.empty_cache()
            i=q["index"]
            order_seed=arm_seed(p,r,rule,i)
            run.rng.seed(order_seed)
            run.tags=dict(pr=p,run=r,rule=rule,index=i,pos=j,extra=i>=OFFSET)
            with specialize(mod,q,ops):
                start=sync_time()
                torch.manual_seed(seed)
                if f in ("K","L"):
                    assert mod.draw(q,t)==seed
                run.write("open_input",q=q,arm_seed=order_seed)
                ok=evaluate(run,mod,q,t,env,smoke)
                elapsed=sync_time()-start
            run.write("close_input",ok=bool(ok),cost=elapsed,hw=telemetry())
            if not ok:
                failed.append(i)
                print("invalid",p,r,rule,i,flush=True)
        run.tags={}
        run.write("complete",count=len(plan),failures=failed,hw=telemetry())
        print("completed",p,r,rule,len(plan),failed,flush=True)


if __name__=="__main__":
    c=ArgumentParser(description=__doc__)
    c.add_argument("--pr",required=True,type=int,choices=FRAME)
    c.add_argument("--run",required=True,type=int,choices=range(4))
    c.add_argument("--rule",required=True,choices=RULES)
    c.add_argument("--path",type=Path,required=True)
    a=c.parse_args()
    main(a.pr,a.run,a.rule,a.path)
