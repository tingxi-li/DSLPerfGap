"""J. Host binding, independent references and prospective old/old/new execution."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as ct
from functools import lru_cache,partial
from hashlib import sha256
from itertools import accumulate
import json
from math import prod
from pathlib import Path

import torch
from experiments.pilot.common import session,sync_time,telemetry
from .build import HERE,RESULTS
from .design import read
from .ggml import launches
from .ort_build import library,MANIFEST,digest
from .ort_design import OPS,arms,seed,sequence,state,verify
from .ort_frame import revisions

FILES=("ort.py","ort_build.py","ort_common.cuh","ort_entry.cuh","ort_buffers.cuh","ort_bind.py",
       "ort_frame.py","ort_design.py","ort_grid.csv","ort_public.csv","ort_revisions.csv","ort_frame.csv",
       "ORT.md","ORT_EXEC.md","design.py","ggml.py","graph_nodes.py","locked.sh")
PARAMS=(ct.c_int64*64)*16
PAD=128


def manifest():
    entries=read(RESULTS/MANIFEST)
    assert len(entries)==2*len(OPS)
    commits=revisions()
    for row in entries:
        pr,side=int(row["pr"]),row["side"]
        assert digest(library(pr,side).read_bytes())==row["compiled"]
        assert row["revision"]==commits[pr][side] and row["sha256"]==commits[pr][side+"_sha256"]
        assert row["arch"]=="".join(map(str,torch.cuda.get_device_capability()))
    return entries


@lru_cache(maxsize=None)
def binary(pr,side):
    dll=ct.CDLL(str(library(pr,side)),mode=ct.RTLD_LOCAL)
    dll.ort_setup.argtypes=[ct.POINTER(ct.c_void_p),ct.POINTER(PARAMS)]
    dll.ort_setup.restype=ct.c_void_p
    dll.ort_launch.argtypes=[ct.c_void_p,ct.c_void_p]
    dll.ort_launch.restype=ct.c_int
    dll.ort_destroy.argtypes=[ct.c_void_p]
    dll.ort_destroy.restype=None
    return dll


def guarded(shape,dtype,device,guards,offset=0):
    n=prod(shape)
    start=PAD+offset
    data=torch.full((start+n+PAD,),25,dtype=dtype,device=device)
    guards.extend((data[:start],data[start+n:]))
    return data[start:start+n].view(shape)


def index_data(case,device):
    x=case["shape"]
    idx,=case["extra"]
    axis,b=case["opt"]
    dtype=torch.int64 if b==8 else torch.int32
    dist=case["dist"]
    if dist in ("ordered","permutation"):
        pattern=(torch.arange(x[axis],device=device) if dist=="ordered" else
                 torch.randperm(x[axis],device=device))[:idx[axis]]
        view=[1 for _ in x]
        view[axis]=-1
        return pattern.to(dtype).view(view).expand(idx).contiguous()
    if dist=="same":
        return torch.randint(0,x[axis],(1,),dtype=dtype,device=device).expand(idx).contiguous()
    upper=min(x[axis],16) if dist=="head16" else x[axis]
    return torch.randint(0,upper,idx,dtype=dtype,device=device)


def sliced_shape(case):
    shape=case["shape"]
    axis,a,b,step=case["opt"]
    s=[slice(None)]*len(shape)
    s[axis]=slice(a,b,step)
    return tuple(s)


def tensors(case,device="cuda"):
    """Torch semantic references do not call the submitted operators."""
    op=case["op"]
    shape,out,extra,opt=map(case.get,("shape","out","extra","opt"))
    dtype={"f16":torch.float16,"f32":torch.float32}[case["dtype"]]
    def draw(s):
        return torch.rand(s,device=device,dtype=dtype)

    if op=="onehot":
        axis,depth,off=opt
        idx=torch.randint(depth,shape,device=device)
        one=torch.nn.functional.one_hot(idx,depth).movedim(-1,axis).to(dtype)
        return [idx],[one if off==0 else one*2-1]
    if op=="where":
        a=draw(shape)>0.5
        b,c=map(draw,extra)
        return [a,b,c],[torch.where(a,b,c)]
    x=draw(shape)
    if op=="tile":
        ref=x.repeat(extra[0])
    elif op=="expand":
        ref=x.expand(out)
    elif op in ("resize","upsample"):
        ref=x
        for a,factor in enumerate(extra[0]):
            if factor>1:
                ref=torch.repeat_interleave(ref,factor,dim=a)
    elif op=="transpose":
        ref=x.permute(extra[0])
    elif op in ("scatter_elements","gather_elements"):
        idx=index_data(case,device)
        axis=opt[0]
        if op=="gather_elements":
            return [x,idx],[x.gather(axis,idx.long())]
        updates=-1.-draw(idx.shape)
        return [x,idx,updates],[x.scatter(axis,idx.long(),updates)]
    elif op=="slice":
        ref=x[sliced_shape(case)]
    elif op=="split":
        return [x],list(x.split(extra[0],opt[0]))
    elif op=="pad":
        pairs=zip(*extra,strict=True)
        pads=tuple(v for p in reversed(list(pairs)) for v in p)
        ref=torch.nn.functional.pad(x,pads,value=-1.)
    else:
        raise ValueError(op)
    assert tuple(ref.shape)==out
    return [x],[ref]


def fields(case,side,arm):
    shape,out,extra,opt=map(case.get,("shape","out","extra","opt"))
    op=case["op"]
    override=int(arm not in ("old","aa","new"))
    if op=="where":
        return [(),shape,*extra,out]
    if op=="onehot":
        return [opt,shape]
    if op=="split":
        return [(*opt,override),shape,*extra]
    if op=="slice":
        axis,start,end,step=opt
        rank=len(shape)
        starts=[0]*rank
        ends=list(shape)
        steps=[1]*rank
        starts[axis],ends[axis],steps[axis]=start,end,step
        k=axis+1+int(axis+1<rank)
        if case["pr"]==13641 and side=="new":
            k=1+int(prod(shape[:axis])>1)+int(prod(shape[axis+1:])>1)
        return [(rank if override else k,override),shape,out,starts,ends,steps]
    if op in ("scatter_elements","gather_elements"):
        return [(*opt,override),shape,*extra]
    return [(*opt,override),shape,out,*extra]


def split_data(case,ys):
    parts,=case["extra"]
    return [torch.tensor(v,device=ys[0].device,dtype=torch.int64)
            for v in ([out.data_ptr() for out in ys],parts,list(accumulate(parts)),
                      [j for j,n in enumerate(parts) for _ in range(n)])]


def launch(dll,handle,stream):
    if dll.ort_launch(handle,stream):
        raise RuntimeError("launch status")


def bind(stack,case,arm,inp,ys,guards,extra,metadata):
    op=case["op"]
    side="old" if arm in ("old","aa") else "new"
    dll=binary(case["pr"],side)
    aux=[]
    if op in ("expand","scatter_elements","resize"):
        buf=guarded((8192,),torch.uint8,"cuda",guards)
        sync_time()  # The C binding stages metadata by synchronous copies.
        aux=[buf]
        if op=="resize":
            n=32*(sum(case["out"])+len(case["out"])+1)
            aux.append(guarded((n,),torch.uint8,"cuda",guards))
        pointers=inp+ys+aux
    elif op=="split":
        aux=split_data(case,ys)
        pointers=inp+aux+ys
    else:
        pointers=inp+ys
    extra.extend(aux)
    ptrs=(ct.c_void_p*len(pointers))(*(z.data_ptr() for z in pointers))
    params=PARAMS()
    for i,values in enumerate(fields(case,side,arm)):
        assert len(values)<64
        params[i][0]=len(values)
        for j,v in enumerate(values):
            params[i][j+1]=v
    action=dll.ort_setup(ptrs,ct.byref(params))
    if not action:
        raise RuntimeError((case,arm))
    stack.callback(dll.ort_destroy,action)
    if aux:
        sync_time()
        for z in (aux if op=="split" else aux[:1]):
            metadata.append((z,z.clone()))
    return partial(launch,dll,action,torch.cuda.current_stream().cuda_stream)


def stamp(tensors):
    # Fingerprint a fixed prefix. Full input immutability is checked separately.
    h=sha256()
    for t in tensors:
        h.update(t.reshape(-1)[:1024].cpu().numpy().tobytes())
    return h.hexdigest()


def measure(run,case,stack,smoke):
    start=sync_time()
    original,refs=tensors(case)
    assert sum(x.numel() for x in refs)==case["size"]
    guards,extra,metadata=[],[],[]
    inp=[guarded(t.shape,t.dtype,t.device,guards,case["offset"]).copy_(t) for t in original]
    outputs={a:[guarded(t.shape,t.dtype,t.device,guards,case["offset"]) for t in refs] for a in arms(case)}
    inputs=stamp(inp)
    direct={a:bind(stack,case,a,inp,ys,guards,extra,metadata) for a,ys in outputs.items()}

    def poison():
        for ys in outputs.values():
            for t in ys:
                t.fill_(float("nan"))

    def check(label):
        # Concatenate the small guard tensors in one operation, grouping by type.
        valid_guards=all(bool(torch.all(torch.cat([z for z in guards if z.dtype==kind])==
                                    (True if kind==torch.bool else 25)))
                         for kind in sorted({v.dtype for v in guards},key=str))
        intact=all(torch.equal(a,b) for a,b in zip(inp,original,strict=True))
        unchanged=all(torch.equal(a,b) for a,b in metadata)
        wrong={}
        for name,ys in outputs.items():
            wrong[name]=sum(0 if torch.equal(y,z) else int((y!=z).sum()) for y,z in zip(ys,refs,strict=True))
        ok=intact and unchanged and valid_guards and not any(wrong.values())
        run.write("check",stage=label,intact=intact,metadata=unchanged,guards=valid_guards,wrong=wrong,valid=ok)
        if not ok:
            print("invalid",case["pr"],case["index"],label,wrong,intact,unchanged,valid_guards,flush=True)
        return ok

    poison()
    for name in run.order(direct):
        direct[name]()
    if not check("initial"):
        run.write("invalid",reason="initial")
        return False
    poison()
    sync_time()
    replays,nodes={},{}
    for name in run.order(direct):
        graph=torch.cuda.CUDAGraph(keep_graph=True)
        graph.capture_begin()
        direct[name]()
        graph.capture_end()
        graph.instantiate()
        nodes[name]=launches(graph)
        replays[name]=graph.replay
        graph.replay()
    if not check("captured"):
        run.write("invalid",reason="captured")
        return False
    run.write("setup",nodes=nodes,input_prefix=inputs,elapsed=sync_time()-start)
    ok=True
    if not smoke:
        jobs={"direct":direct,"graph":replays}
        for phase in run.order(jobs):
            poison()
            run.bench(jobs[phase],phase,blocks=31,prep="evict")
            ok=check(phase) and ok
    run.write("finish",valid=ok,elapsed=sync_time()-start)
    return ok


@torch.inference_mode()
def main(args):
    root=RESULTS/"ort"
    if args.smoke:
        assert args.out.resolve()!=root.resolve()
    else:
        assert args.pr is None
    verify()
    path=args.out/f"ort-{args.run}.jsonl.gz"
    compiled=manifest()
    with session(path,seed(args.run),[str(HERE/f) for f in FILES]) as run:
        run.write("change",smoke=args.smoke,builds=compiled,run=args.run)
        failures=[]
        count=0
        for pos,x in enumerate(sequence(args.run)):
            pr,i=x["pr"],x["index"]
            if args.pr and pr not in args.pr:
                continue
            s=(1_000_000_000*(1+args.run)+pr*1000+x["source_id"])
            run.tags=dict(pr=pr,index=i,run=args.run,pos=pos)
            run.write("case",params=state(x),input_seed=s)
            print("begin",args.run,pr,i,x["op"],x["size"],flush=True)
            torch.manual_seed(s)
            with ExitStack() as cleanup:
                success=measure(run,x,cleanup,args.smoke)
            if not success:
                failures.append((pr,i))
            count+=1
        run.tags={}
        run.write("complete",hw=telemetry(),failures=failures,count=count)
        print("checked",count,"invalid",failures,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--pr",type=int,nargs="+",choices=OPS)
    p.add_argument("--out",type=Path,default=RESULTS/"ort")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
