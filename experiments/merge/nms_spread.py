"""Historical #8766 and #8925 on translated public draws."""
from argparse import ArgumentParser
from pathlib import Path

import torch
import torchvision

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .nms_design import THRESHOLD, input_seed, labels, make_cpu
from .nms_build import libraries
from .nms_runtime import bind, index_result, input_record, stock, table, trace
from .nms_bench import measure
from .nms_spread_design import (anchors, certificate, endpoint, grid, key, packed, seed, transformed)

PROTOCOL=("NMS_SPREAD.md","NMS.md","nms_revisions.csv","nms_public.csv","nms_build.py",
          "nms_source.py","nms_design.py","nms_runtime.py","nms_bench.py","nms_spread_design.py","nms_spread.py")


def public(x,num):
    box,scores,idx,oracle=make_cpu(x,num)
    orig=tuple(t.numpy() for t in (box,scores,idx))
    return orig,certificate(orig,oracle)


def case(run,x,count,mode,initial,r,libs,smoke):
    phase,pair=endpoint(x)
    names=labels((pair,))
    original,anchor=initial
    inputs,expected,shape=transformed(original,count,mode)
    tensors=tuple(torch.from_numpy(t).cuda() for t in inputs)
    args=(*(tensors if x.classes else tensors[:2]),THRESHOLD)
    funcs=bind(table(libs,names),args)
    detail=certificate(inputs,expected)
    assert input_record(args,expected)==detail
    if count==1 and mode=="draw":
        assert anchor==detail
    reference=index_result(stock(args),expected)
    paths={k:trace(k,args,libs,expected) for k in (pair.old,pair.new)}
    run.write("input",ancestor=x.key,input_seed=input_seed(x,r),info=detail,spread=shape,mode=mode,
              anchor=packed(original) if count==1 and mode=="draw" else None,
              reference=reference,paths=paths,hw=telemetry())
    measure(run,funcs,phase,lambda k,f:index_result(f(),expected),smoke)
    assert input_record(args,expected)==detail
    assert index_result(stock(args),expected)==reference
    run.write("end_input",hw=telemetry())


@torch.inference_mode()
def main(args):
    out=args.out
    assert not args.smoke or (args.run==0 and out.resolve()!=(RESULTS/"nms_spread").resolve())
    libs,builds=libraries()
    number=3 if args.smoke else args.run
    with session(out/f"shift-{args.run}.jsonl.gz",seed(number),[HERE/t for t in PROTOCOL]) as run:
        run.tags=dict(run=args.run,smoke=args.smoke,panel="spread")
        run.write("libs",builds=builds,torchvision=torchvision.__version__)
        sources={x.key:public(x,number) for x in anchors()}
        plan=run.order(grid(args.smoke))
        for j,(x,count,mode) in enumerate(plan):
            run.tags["key"]=key(x,count,mode)
            case(run,x,count,mode,sources[x.key],number,libs,args.smoke)
            print("Spread",j+1,"of",len(plan),run.tags["key"],flush=True)
        del run.tags["key"]


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RESULTS/"nms_spread")
    p.add_argument("--run",type=int,required=True,choices=range(3))
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
