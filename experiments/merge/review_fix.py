"""A100 replay of four dated revisions on SGLang's grouped decode path."""
import ast
from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
import gc
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.common import load_py,session,sync_time,telemetry
from .build import HERE,CACHE,RESULTS
from .chain_driver import chain
from .driver_graph import launches
from .lineage_loader import Revision,extract
from .review_fix_source import ATTENTION,COMMITS,FILES,check,git,digest
from .review_fix_design import (ARMS,BLOCKS,COPIES,MAX_LENGTH,MENU,PHASES,
                                schedule,seed)


SOURCES=("REVIEW_FIX.md","review_fix.py","review_fix_design.py","review_fix_source.py",
         "review_fix_sources.csv","lineage_loader.py","lineage_design.py","gems_loader.py",
         "driver_graph.py","chain_driver.py","design.py","stats.py","build.py","accounts.csv",
         "locked.sh")
DTYPE=torch.bfloat16


def load():
    info=check()
    pairs={}
    for arm in ARMS:
        if arm=="aa":
            continue
        obj=Revision(dict(pr=47410,project="sglang",operation="decode",before=COMMITS[arm],
                          path=ATTENTION),"before")
        record,=[m for m in info if m["name"]==arm]
        assert obj.hashes=={ATTENTION:record["attention"],FILES["score"]:record["score"]}
        pairs[arm]=obj
    pairs["aa"]=pairs["base"]
    # Common metadata kernel across all seven commits.
    source=git("sglang","show",COMMITS["base"]+":"+FILES["metadata"])
    func=extract(source,ast.FunctionDef,"get_num_kv_splits_triton")
    text="import triton\nimport triton.language as tl\n"+func
    path=CACHE/"review_fix"/(digest(text)+".py")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        path.write_text(text)
    assert path.read_text()==text
    scheduler=load_py("review_splits_"+digest(text)[:12],path).get_num_kv_splits_triton
    return info,pairs,scheduler,digest(text)


def signature(x):
    return sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def ref(q,k,v,scale):
    # FP32 BMM, computing one sequence at a time to avoid expanding KV across heads.
    b,h,dk=q.shape
    n=k.size(0)//b
    kv=k.size(1)
    answer=[]
    for i in range(b):
        query=q[i].float().view(kv,h//kv,dk)
        keys=k[i*n:(i+1)*n].float().permute(1,2,0)
        values=v[i*n:(i+1)*n].float().transpose(0,1)
        probs=torch.softmax(torch.bmm(query,keys)*scale,dim=-1)
        answer.append(torch.bmm(probs,values).reshape(h,-1))
    return torch.stack(answer)


def compare(x,y):
    a,b=x.float(),y.float()
    d=(a-b).abs()
    good=bool(torch.isfinite(d).all())
    return dict(finite=good,bad=int((d>.02+.02*b.abs()).sum()) if good else x.numel(),
                changed=int((d!=0).sum()),max_abs=d.max().item() if good else None,
                l2=((a-b).norm()/b.norm().clamp_min(1e-8)).item() if good else None)


def random_input(shape,number):
    g=torch.Generator(device="cuda")
    g.manual_seed(number)
    return torch.randn(shape,generator=g,dtype=DTYPE,device=g.device)


class Input:
    def __init__(self,case,sm,scheduler):
        self.case=case
        b=case.batch
        n=case.length
        h,kv,d,dv=case.dimensions
        cap=case.cap(sm)
        # Generate equal batch prefixes regardless of the active batch and mode.
        count=max(8,b)
        salt=176000+n
        self.q=random_input((count,h,d),salt)[:b]
        self.k=random_input((count*n,kv,d),salt+1)[:b*n]
        self.v=self.k[:,:,:dv] if case.mla else random_input((b*n,kv,dv),salt+2)
        self.y=torch.empty((b,h,dv),device="cuda",dtype=DTYPE)
        self.a=torch.empty((b,h,cap,dv),device="cuda",dtype=torch.float32)
        self.lse=torch.empty((b,h,cap),device="cuda",dtype=torch.float32)
        lens=torch.full((b,),n,dtype=torch.int32,device="cuda")
        if case.mode=="normal":
            splits=torch.empty_like(lens)
            scheduler[(1,)](splits,lens,b,1,h,kv,cap,sm,MAX_NUM_SEQ=256)
        else:
            splits=(lens+255)//256
        self.splits=splits
        assert splits.tolist()==[case.requested(sm)]*b
        self.scale=d**-.5
        self.expected=ref(self.q,self.k,self.v,self.scale)
        self.args=dict(q=self.q,k_buffer=self.k,v_buffer=self.v,o=self.y,
                       kv_indptr=torch.arange(b+1,device="cuda",dtype=torch.int32)*n,
                       kv_indices=torch.arange(n*b,device="cuda",dtype=torch.int32),
                       attn_logits=self.a,attn_lse=self.lse,num_kv_splits=splits,
                       max_kv_splits=cap,sm_scale=self.scale,k_scale=1.,v_scale=1.,
                       has_mla=case.mla,enable_lean=False,page_size=1)

    def manifest(self):
        v=self.v
        return dict(q=signature(self.q),k=signature(self.k),
                    v=signature(v) if v.data_ptr()!=self.k.data_ptr() else "latent",
                    shape=list(v.shape),stride=list(v.stride()),reference=signature(self.expected),
                    splits=self.splits.tolist(),index=signature(self.args["kv_indices"]),
                    indptr=signature(self.args["kv_indptr"]),scale=self.scale)

    def poison(self):
        for t in (self.y,self.a,self.lse):
            t.fill_(float("nan"))

    def intermediate(self,sm):
        live=self.case.live(sm)
        a,l=self.a[:,:,:live],self.lse[:,:,:live]
        assert bool(torch.isfinite(a).all() & torch.isfinite(l).all())
        return [signature(a),signature(l)]


def recorded_calls(module,arm,x):
    params=x.args.copy()
    if arm=="fixed":
        params["stop_at_request_splits"]=x.case.mode=="deterministic"
    both=partial(module.decode_attention_fwd,**params)
    stage={}
    def watch(k,f):
        def original(*a,**kw):
            assert k not in stage
            stage[k]=partial(f,*a,**kw)
            return f(*a,**kw)
        return original
    # Record how the unmodified outer launcher calls the two inner ones.
    with ExitStack() as ctx:
        for k,n in (("stage1","_decode_grouped_att_m_fwd"),("stage2","_decode_softmax_reducev_fwd")):
            ctx.enter_context(patch.object(module,n,watch(k,getattr(module,n))))
        both()
    assert tuple(stage)==("stage1","stage2")
    return dict(both=both,**stage)


def capture(ctx,run,case,sm,inputs,modules):
    graphs={}
    actions={}
    values={}
    info={}
    trace={}
    stream=torch.cuda.current_stream().cuda_stream
    order=run.order(range(len(ARMS)))
    for i in order:
        arm=ARMS[i]
        obj=modules[arm]
        with obj.selected():
            inputs.poison()
            calls=recorded_calls(obj.mod,arm,inputs)
            direct=inputs.y.clone()
            inter=inputs.intermediate(sm)
            truth=compare(direct,inputs.expected)
            inputs.poison()
            for k in ("stage1","stage2"):
                calls[k]()
            assert torch.equal(inputs.y,direct) and inter==inputs.intermediate(sm)
            values[arm]=direct
            info[arm]=dict(reference=truth,output=signature(direct),intermediate=inter)
            for k in PHASES:
                op=calls[k]
                op()
                sync_time()
                g=graphs[k,arm]=torch.cuda.CUDAGraph(keep_graph=True)
                g.capture_begin()
                op()
                g.capture_end()
                trace.setdefault(arm,{})[k]=launches(g)
                for n in (1,COPIES):
                    actions[k,arm,n]=ctx.enter_context(chain(g,stream,n))
    for a,y in values.items():
        info[a]["old"]=compare(y,values["base"])
        info[a]["draft"]=compare(y,values["draft"])
    assert all(info["base"][k]==info["aa"][k] for k in ("output","intermediate"))
    assert trace["base"]==trace["aa"]
    run.write("capture",order=order,trace=trace,results=info)
    return graphs,actions,values,all(
        not v["reference"]["bad"] and not v["old"]["bad"] for v in info.values())


def replay(inputs,actions,k,a,count):
    inputs.poison()
    if k=="stage2":
        actions["stage1",a,1]()
    actions[k,a,count]()
    if k=="stage1":
        actions["stage2",a,1]()


def verify(run,inputs,actions,values,stage):
    order=run.order(range(len(MENU)))
    statuses={}
    for n in (1,COPIES):
        statuses[n]=[False]*len(MENU)
        for i in order:
            op,arm=MENU[i]
            replay(inputs,actions,op,arm,n)
            statuses[n][i]=torch.equal(inputs.y,values[arm])
    run.write("check",stage=stage,order=order,passed=statuses)
    return all(all(v) for v in statuses.values())


def measure(run,x,actions,values,events):
    logs=torch.empty((BLOCKS,len(MENU),*x.y.shape),device=x.y.device,dtype=x.y.dtype)
    copies=[[logs[j,i] for i in range(len(MENU))] for j in range(BLOCKS)]
    orders=[run.order(range(len(MENU))) for j in range(BLOCKS)]
    reference=torch.stack([values[a] for _,a in MENU])
    start=sync_time()
    torch.cuda._sleep(10000000)
    for j,order in enumerate(orders):
        for pos,i in enumerate(order):
            k,arm=MENU[i]
            if k=="stage2":
                actions["stage1",arm,1]()
            run.scratch.fill_((i+j)%241)
            actions[k,arm,1]()
            a,b=events[j][pos]
            a.record()
            actions[k,arm,COPIES]()
            b.record()
            if k=="stage1":
                actions["stage2",arm,1]()
            copies[j][i].copy_(x.y)
    elapsed=sync_time()-start
    raw=[[round(a.elapsed_time(b)*1000,6) for a,b in group] for group in events]
    exact=(logs==reference.unsqueeze(0)).flatten(2).all(dim=2).sum(dim=0).tolist()
    run.write("time",order=orders,elapsed_us=raw,wall_s=elapsed,exact=exact,hw=telemetry())
    return all(v==BLOCKS for v in exact)


def one(run,t,sm,events,modules,scheduler,smoke):
    x=Input(t,sm,scheduler)
    inputs=x.manifest()
    run.write("case",spec=t.description(sm),inputs=inputs)
    with ExitStack() as ctx:
        graphs,actions,values,numerical=capture(ctx,run,t,sm,x,modules)
        assert len(graphs)==len(MENU)
        ok=verify(run,x,actions,values,"before") and numerical
        if ok and not smoke:
            ok=measure(run,x,actions,values,events)
        ok=verify(run,x,actions,values,"after") and ok
        assert x.manifest()==inputs
        sync_time()
    return ok


@torch.no_grad()
def main(r,folder,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    with session(folder/f"review-{r}.jsonl.gz",seed(r),[HERE/f for f in SOURCES]) as run:
        sm=torch.cuda.get_device_properties(0).multi_processor_count
        info,modules,scheduler,source=load()
        run.write("configuration",run=r,sm=sm,commits=info,scheduler=source,smoke=smoke,
                  blocks=BLOCKS,copies=COPIES,menu=MENU,max_length=MAX_LENGTH,
                  allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        events=[]
        if not smoke:
            for _ in range(BLOCKS):
                events.append([])
                for _ in MENU:
                    pair=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    for event in pair:
                        event.record()
                    events[-1].append(pair)
        invalid=[]
        for pos,t in enumerate(schedule(r)):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            begin=sync_time()
            run.tags=dict(run=r,position=pos,case=t.key)
            ok=one(run,t,sm,events,modules,scheduler,smoke)
            elapsed=sync_time()-begin
            if not ok:
                invalid.append(t.key)
            run.write("case_end",passed=ok,intact=True,wall_s=elapsed,
                      bytes=torch.cuda.max_memory_allocated(),hw=telemetry())
            print("Review",r,pos+1,t.key,round(elapsed,2),"s",ok,flush=True)
        print("Complete",r,"invalid",invalid,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--run",type=int,choices=range(3),required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",type=Path,default=RESULTS/"review_fix")
    opt=parser.parse_args()
    assert not opt.smoke or opt.out.resolve()!=(RESULTS/"review_fix").resolve()
    main(opt.run,opt.out,opt.smoke)
