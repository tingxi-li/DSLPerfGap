"""One historical implementation, public suite first, then two tests. Separate process per rule."""
from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
import importlib
from pathlib import Path

import torch
from experiments.pilot.common import session, sync_time, telemetry
from .neighbors import load, evaluate, files, MODULES, validate_inputs
from .author_order_design import (FRAME, RULES, ROUNDS, HERE, input_seed, launch_seed, task,
                                  slot, arms, RELEASE)

FIXED=[HERE/"AUTHOR_ORDERS.md",HERE/"author_trial.py",HERE/"author_orders.py",
       HERE/"author_order_design.py",RELEASE]


def main(p,r,policy,path):
    assert not path.exists()
    f=FRAME[p]
    phase=validate_inputs(p)
    mod=importlib.import_module("."+MODULES[f],package=__package__)
    plan=task(p,r,policy)
    t=slot(r)
    context=torch.inference_mode if f in ("FW","J") else torch.no_grad if f=="L" else nullcontext
    with context(), session(path,launch_seed(p,t),[*files(mod),*FIXED]) as run, ExitStack() as stack:
        builds,env=load(mod,stack,p)
        seed=input_seed(p,t)
        run.write("configuration",pr=p,frame=f,run=r,slot=t,smoke=False,n=len(plan),phase=phase,
                  rule=policy,input_seed=seed,indices=[q["index"] for q in plan],**builds)
        failed=[]
        for j,q in enumerate(plan):
            torch.cuda.empty_cache()
            i=q["index"]
            order_seed=arms(p,r,i)
            run.rng.seed(order_seed)
            run.tags=dict(pr=p,run=r,rule=policy,index=i,pos=j,extra=j>=len(plan)-2)
            start=sync_time()
            torch.manual_seed(seed)
            if f in ("K","L"):
                assert mod.draw(q,t)==seed
            run.write("open_input",q=q,arm_seed=order_seed)
            ok=evaluate(run,mod,q,t,env,False)
            elapsed=sync_time()-start
            run.write("close_input",ok=bool(ok),cost=elapsed,hw=telemetry())
            if not ok:
                failed.append(i)
                print("invalid",p,r,policy,i,flush=True)
        run.tags={}
        run.write("complete",count=len(plan),failures=failed,hw=telemetry())
        print("completed",p,r,policy,len(plan),failed,flush=True)


if __name__=="__main__":
    c=ArgumentParser(description=__doc__)
    c.add_argument("--pr",required=True,type=int,choices=FRAME)
    c.add_argument("--run",required=True,type=int,choices=ROUNDS)
    c.add_argument("--rule",required=True,choices=RULES)
    c.add_argument("--path",type=Path,required=True)
    args=c.parse_args()
    main(args.pr,args.run,args.rule,args.path)
