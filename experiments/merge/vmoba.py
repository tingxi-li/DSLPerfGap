"""Real QKV and the SGLang threshold selector, stopping before attention."""
import argparse
import gc
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.common import load_py, session, telemetry
from .build import CACHE, HERE, RESULTS
from .gems_loader import Revision
from .lineage_design import REPOS, git
from .models import directory
from .snapshots import history
from .vmoba_assets import verify

PATH="python/sglang/multimodal_gen/csrc/attn/vmoba_attn/vmoba/vmoba.py"
FILES=("VMOBA.md","wan.csv","vmoba.py","vmoba_assets.py","lineage_design.py",
       "gems_loader.py","snapshots.py","history.csv","models.py","locked.sh")
CHUNKS={16:(1,16,16),32:(1,8,16),64:(1,8,8),128:(1,4,8),256:(1,4,4),512:(1,2,4)}
THRESHOLDS=(.25,.90)
ARMS={"old":("old","old"),"aa":("old","old"),"any":("new","old"),
      "argmax":("old","new"),"new":("new","new"),"torch":("torch","torch")}


class Collected(Exception):
    pass


def upstream():
    code=git("sglang","show",REPOS["sglang"][1]+":"+PATH)
    dest=CACHE/"vmoba"
    dest.mkdir(exist_ok=True,parents=True)
    p=dest/"vmoba.py"
    p.write_text(code)
    mod=load_py("_merge_vmoba",p)
    return mod,hashlib.sha256(code.encode()).hexdigest()


def features(count,device="cuda"):
    from diffusers.models.transformers import transformer_wan as wan
    model=wan.WanTransformer3DModel.from_pretrained(directory("wan")/"transformer",
                  torch_dtype=torch.bfloat16,local_files_only=True).to(device).eval()
    # Intercept the real first attention processor at the final Q,K,V boundary.
    saved=[]
    def trap(q,k,v,*a,**kw):
        assert q.shape==k.shape==v.shape==(1,4096,12,128)
        saved.append((q,k,v))
        raise Collected
    with patch.object(wan,"dispatch_attention_fn",trap):
        for _ in range(count):
            x=torch.randn(1,16,4,64,64,device=device).bfloat16()
            t=torch.tensor([999],device=device)
            text=torch.zeros(1,32,4096,device=device,dtype=x.dtype)
            try:
                model(x,t,text)
            except Collected:
                pass
            else:
                raise ValueError("projection was not intercepted")
    assert len(saved)==count
    return saved


def gates(api,features,chunks):
    args=[]
    def collect(*received):
        args.extend(received[:3])
        raise Collected
    stacked=[]
    for x in features:
        y,n=api.process_moba_input(x,(4,32,32),CHUNKS[chunks])
        assert y.size(1)==4096 and n*chunks==4096
        stacked.append(y.flatten(0,1))
    with patch.object(api,"_select_threshold_query_head",collect):
        try:
            api.moba_attn_varlen(*stacked,torch.tensor([0,4096],device=x.device,dtype=torch.int32),
                                4096,n,1,select_mode="threshold",threshold_type="query_head")
        except Collected:
            pass
    assert len(args)==3 and args[0].shape==(chunks,12,4096)
    return tuple(args)


def selector(api):
    src=inspect.getsource(api._select_threshold_query_head)
    for a,b in (("cond.any(dim=0)","run_any(cond)"),("cond.float().argmax(dim=0)","run_max(cond.float())")):
        assert src.count(a)==1
        src=src.replace(a,b)
    table={"torch":torch}
    exec(compile(src,PATH,"exec"),table)
    def invoke(args,th,anyfn,maxfn):
        table.update(run_any=anyfn,run_max=maxfn)
        return table["_select_threshold_query_head"](*args,th)
    return invoke


def actual(api,router,gate,th):
    out=api._select_threshold_query_head(*gate,th)
    seen={}
    def capture(key,x):
        assert key not in seen
        seen[key]=x
        return torch.any(x,dim=0) if key=="any" else torch.argmax(x,dim=0)
    val=router(gate,th,lambda x:capture("any",x),lambda x:capture("argmax",x))
    assert torch.equal(out,val)
    x=seen["any"]
    assert torch.equal(x.float(),seen["argmax"])
    assert not bool((x[:-1]&~x[1:]).any())
    return out,seen


def operators():
    ops={}
    for key,pr in (("any",12859),("argmax",952)):
        row=history()[pr]
        for name,side in (("old","before"),("new","after")):
            ops[key,name]=Revision(row,side,CACHE/"fg"/row[side])
    return ops


def apply(ops,key,name,x):
    if name=="torch":
        return getattr(torch,key)(x,dim=0)
    rev=ops[key,name]
    with rev.selected():
        return getattr(rev.mod,"any_dim" if key=="any" else "argmax")(x,dim=0)


def run_selector(ops,router,gate,th,arm):
    a,b=ARMS[arm]
    return router(gate,th,lambda x:apply(ops,"any",a,x),lambda x:apply(ops,"argmax",b,x))


def measure(run,api,ops,qkv,chunks,th):
    gate=gates(api,qkv[0],chunks)
    router=selector(api)
    _,slot=actual(api,router,gate,th)
    # The self-chunk mask is expanded over heads. The layout is identical for
    # every request, so reuse this exact view and refresh only the gate.
    assert len(gate)==3
    graphs={}
    for k,x in slot.items():
        def call(arm,k=k,x=x):
            return apply(ops,k,"old" if arm=="aa" else arm,x)
        graphs[k]=run.capture({a:lambda a=a:call(a) for a in ("old","aa","new","torch")},k)
    graphs["full"]=run.capture({a:lambda a=a:run_selector(ops,router,gate,th,a)
                                for a in ARMS},"full")
    for j,features in enumerate(qkv):
        fresh=gates(api,features,chunks)
        for i in (1,2):
            assert torch.equal(fresh[i],gate[i]) and fresh[i].stride()==gate[i].stride()
        gate[0].copy_(fresh[0])
        out,seen=actual(api,router,fresh,th)
        ref={"full":out}
        for k,x in seen.items():
            assert x.stride()==slot[k].stride()
            slot[k].copy_(x)
            ref[k]=apply(ops,k,"torch",x)
        first=torch.where(ref["any"],ref["argmax"],chunks)
        run.write("path",request=j,first_mean=first.float().mean().item(),
                  never=int((first==chunks).sum()),density=slot["any"].float().mean().item(),
                  selected=int(out.sum()),shape=list(slot["any"].shape),
                  any_stride=list(slot["any"].stride()),argmax_stride=list(slot["argmax"].stride()),
                  gate_stride=list(gate[0].stride()),contiguous=slot["any"].is_contiguous())
        for phase in run.order(graphs):
            g=graphs[phase]
            for a,(fn,y) in g.items():
                fn()
                good=bool(y.dtype==ref[phase].dtype and torch.equal(y,ref[phase]))
                run.write("check",arm=a,phase=phase,request=j,passed=good,exact=good)
            for prep in ([None] if phase=="full" else run.order(("repeat","evict"))):
                run.bench({a:v[0] for a,v in g.items()},phase,blocks=11 if phase=="full" else 31,
                          prep=prep,request=j)


@torch.inference_mode()
def main(args):
    path=args.out/f"wan-{args.run}.jsonl.gz"
    with session(path,6720550+args.run*20310,[str(HERE/f) for f in FILES]) as run:
        api,sha=upstream()
        files=verify()
        ops=operators()
        run.tags=dict(run=args.run,model="wan")
        run.write("configuration",qkv=files,git=REPOS["sglang"][1],smoke=args.smoke,source=sha,
                  accelerate=importlib.metadata.version("accelerate"),
                  diffusers=importlib.metadata.version("diffusers"),metadata=[history()[k] for k in (952,12859)])
        qkv=features(1 if args.smoke else 6)
        for c in run.order([16,128,512] if args.smoke else CHUNKS):
            for th in run.order([.25] if args.smoke else THRESHOLDS):
                run.tags.update(chunks=c,threshold=th)
                print("begin",run.tags,flush=True)
                measure(run,api,ops,qkv,c,th)
                gc.collect()
                torch.cuda.empty_cache()
                run.write("complete",hw=telemetry())
                print("done",run.tags,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=int,choices=(0,1,2))
    p.add_argument("--out",type=Path,default=RESULTS/"vmoba")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
