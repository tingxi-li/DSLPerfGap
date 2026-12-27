"""Confirm matched-count and matched-signature deployments on new requests."""
from argparse import ArgumentParser
import gc
from pathlib import Path

import torch
import tvm_ffi

from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .rollout_design import MODELS,audit_batches,plans
from .sites import (CODE,STUDIES,System,make_batch,model_info,modelcheck,op_functions,
                    package_versions,provenance,vision_model)

FILES=CODE+[str(HERE/name) for name in ("rollout.py","rollout_design.py","rollout_batches.csv",
            "rollout_scores.csv","partitions.py","ROLLOUT.md","position.py")]


def measure(run,system,batches):
    x=batches[0].cuda()
    start=sync_time()
    system.forward(x,{},collect=True)
    order=[name for name,_ in system.order]
    key=tuple(run.tags[k] for k in ("model","size","batch"))
    chosen=plans(key,order,system.nodes)
    run.write("trace",plan=chosen,n=len(order),order=order,signatures=system.nodes,collect_s=sync_time()-start)
    graphs=run.capture({k:lambda plan=p:system.forward(x,plan) for k,p in chosen.items()},"full")
    for j,batch in enumerate(batches):
        x.copy_(batch)
        for fn,y in graphs.values():
            fn()
        for arm,(_,y) in graphs.items():
            run.write("check",phase="full",request=j,arm=arm,
                      **modelcheck(y,graphs["old"][1],graphs["stock"][1],system.model!="unet"))
        run.bench({k:g[0] for k,g in graphs.items()},"full",request=j,blocks=11)
    run.write("complete",peak=torch.cuda.max_memory_allocated(),hw=telemetry())


@torch.inference_mode()
def main(args):
    audit_batches()
    model=args.model
    seed=738562+100000*args.run+1000*MODELS.index(model)
    with session(args.out/f"{model}-{args.run}.jsonl.gz",seed,FILES) as run,tvm_ffi.use_torch_stream():
        funcs=op_functions("gn")
        net=vision_model(model).cuda()
        run.tags=dict(op="gn",model=model,pr=1112,run=args.run)
        run.write("configuration",metadata=model_info(model),packages=package_versions(),
                  implementation=provenance("gn"),smoke=args.smoke)
        for size,b in run.order(STUDIES["gn",model]):
            if args.smoke and (size,b)!=STUDIES["gn",model][0]:
                continue
            run.tags.update(size=size,batch=b)
            batches=make_batch(run,model,net,args.run+5,6,b,size)
            torch.cuda.reset_peak_memory_stats()
            print("start",run.tags,flush=True)
            measure(run,System("gn",model,net,funcs),batches)
            print("complete",run.tags,flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,required=True)
    cli.add_argument("--model",choices=MODELS,required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path,default=RESULTS/"rollout")
    main(cli.parse_args())
