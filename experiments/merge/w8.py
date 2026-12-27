"""Paired W8A8 model checks using the reported checkpoint and two width controls."""
import argparse
from collections import Counter
import gc
from pathlib import Path

import torch

from experiments.pilot.assets import CORPUS, HASHES, digest
from experiments.pilot.common import session, compare, telemetry, sync_time
from .build import HERE, RESULTS
from .decode_step import Step, select
from .lm_scope import Prefill
from .native_build import records, ROOT
from .w8_assets import KEYS
from .w8_build import FOLDER
from .w8_model import load_model, versions, Chain, Quant, VERSIONS, reference
from .w8_data import select_docs

# (phase, batch, query tokens, previous tokens)
CASES = [("prefill",1,n,0) for n in (128,1000,4096)] + [("decode",1,1,1000),("decode",32,1,128)]
FILES = ("W8.md","w8.py","w8_assets.py","w8_weights.csv","w8_build.py","w8_model.py","w8_data.py",
         "w8_documents.csv","native_build.py","native.csv","decode_step.py","lm_scope.py",
         "models.py","moe_assets.py","locked.sh")


def mm_check(m, quantized, y):
    """Check up to 8 x 64 entries using a FP64 dot product of small integers.

    14336 * 128**2 < 2**31. Round to FP32 to match the epilogue.
    A fused bias add may differ at BF16 rounding boundaries.
    """
    q, scale = quantized
    rows = torch.linspace(0, q.shape[0]-1, steps=min(8,q.size(0)), device=q.device).round().long()
    cols = torch.linspace(0, m.w.shape[1]-1, steps=64, device=q.device).round().long()
    mat = q.index_select(0,rows).double()@m.w.index_select(1,cols).double()
    val = (mat.float()*m.scale[cols,0][None,:])*scale[rows]
    if m.bias is not None:
        val = val+m.bias[cols].float()[None,:]
    out = y[rows[:,None],cols[None,:]]
    scores = compare(out,val.to(y.dtype),tol=.008)
    scores["checked"] = out.numel()
    return scores


def check(run,phase,index,request,arms,truth=None,mat=None,quantized=None):
    old = arms["old"][1]
    ref = truth if truth is not None else old
    for arm,(_,y) in arms.items():
        if phase == "op":
            pair = compare(y[0],old[0])
            stock = compare(y[0],ref[0])
            for k,v in ((old,pair),(ref,stock)):
                v["scale"] = compare(y[1],k[1])
                v["exact"] &= v["scale"]["exact"]
                v["finite"] &= v["scale"]["finite"]
        else:
            pair = compare(y,old)
            stock = mm_check(mat,quantized,y) if phase == "module" else compare(y,ref)
            if phase == "full":
                for item, target in [(pair,old), (stock,ref)]:
                    item.update(predictions=y.size(0),
                                same_top1=int(y.argmax(-1).eq(target.argmax(-1)).sum()))
        anchor = stock["strict" if phase=="module" else "exact"] and stock["finite"]
        # The full anchor is the eager old pipeline under the same static history.
        run.write("check",request=request,phase=phase,index=index,arm=arm,pair=pair,
                  reference=stock,anchor_ok=anchor,passed=pair["exact"] and pair["finite"] and anchor,
                  exact=pair["exact"])


def capture(run,system,idx,key,phase,inp):
    def make(arm):
        which = {"aa":"old","ancestor_aa":"ancestor"}.get(arm,arm)
        if phase == "op":
            return lambda:system.backend.quantize(inp,which)
        return lambda:system.backend.project(system.groups[key],inp,which)
    run.tags["index"] = idx
    try:
        return run.capture({arm:make(arm) for arm in ("old","aa","new","ancestor","ancestor_aa")}, phase)
    finally:
        del run.tags["index"]


def measure(run,system,case,batch):
    path,b,n,hist = case
    assert all(tuple(x.shape) == (b,n+hist) for x in batch)
    step = Step(system.net,batch[0]) if path=="decode" else Prefill(system.net,batch[0])
    start = sync_time()
    system.run(step,"old",True)
    calls = system.describe()
    assert all(row["shape"][0]==b*n and row["stride"] == [row["shape"][1],1] for row in calls)
    run.write("trace",calls=calls,selected=system.selected,collect_s=sync_time()-start,
              counts={a:len(p) for a,p in system.plans.items()})
    inputs = {k:v.clone() for k,v in system.inputs.items()}
    for arm in system.plans:
        system.run(step,arm,True)
        run.write("launches",arm=arm,observed=Counter(s for *_,s in system.callbacks))
    graphs = {}
    for idx,key in enumerate(system.selected):
        for phase in ("op","module"):
            graphs[phase,idx] = capture(run,system,idx,key,phase,inputs[key])
    graphs["full",None] = run.capture({a:lambda a=a:system.run(step,a) for a in system.plans},"full")
    for req,ids in enumerate(batch):
        dynamic = step.update(ids)
        step.poison()
        base = system.run(step,"old",True)
        run.write("anchor",request=req,dynamic=compare(base,dynamic))
        refs = {}
        for idx,key in enumerate(system.selected):
            inputs[key].copy_(system.inputs[key])
            refs[idx] = reference(inputs[key])
        for phase,idx in run.order(graphs):
            g = graphs[phase,idx]
            for replay,out in g.values():
                if phase=="full":
                    step.poison()
                replay()
            if phase=="full":
                check(run,phase,idx,req,g,truth=base)
            elif phase=="op":
                check(run,phase,idx,req,g,truth=refs[idx])
            else:
                check(run,phase,idx,req,g,mat=system.groups[system.selected[idx]],quantized=refs[idx])
            for prep in run.order(["evict","repeat"] if phase=="op" else [None]):
                run.bench({arm:fn for arm,(fn,_) in g.items()},phase=phase,index=idx,request=req,
                          blocks={"op":31,"module":15,"full":11}[phase],prep=prep)
    run.write("complete",peak=torch.cuda.max_memory_allocated(),hw=telemetry())


@torch.inference_mode()
def main(args):
    name = args.model
    path = args.out/f"{name}-{args.run}.jsonl.gz"
    with session(path,541873+59*args.run+list(KEYS).index(name),[str(HERE/f) for f in FILES]) as run:
        net,groups,files = load_model(name)
        backend = Quant()
        system = Chain(net,groups,backend)
        ids,requests = select_docs(name,args.run)
        batchids,decode = select(name,args.run,32,6)
        bins = [FOLDER]+[ROOT/f"nx_{i}_{s}" for i,s in VERSIONS.values()]
        run.tags = dict(model=name,run=args.run)
        run.write("configuration",metadata=files,git=[records()[i] for i in (19233,20331)],
                  binaries={x.name:digest(Path((x/"so.txt").read_text())) for x in bins},
                  sources=versions(),method=digest(FOLDER/"method.py"),helpers=digest(FOLDER/"ops.py"),
                  prefill=ids,decode=batchids,corpus=CORPUS,archive=HASHES["data.zip"],smoke=args.smoke)
        for case in run.order([CASES[2],CASES[-1]] if args.smoke else CASES):
            mode,b,n,prev = case
            run.tags.update(path=mode,batch=b,tokens=n,past=prev)
            batch = decode if b>1 else [x[:,:prev+n] for x in requests]
            print("start",run.tags,flush=True)
            torch.cuda.reset_peak_memory_stats()
            measure(run,system,case,batch[:1] if args.smoke else batch)
            print("end",run.tags,round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",choices=KEYS,required=True)
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"w8")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
