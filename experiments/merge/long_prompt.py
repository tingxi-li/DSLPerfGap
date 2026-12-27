"""8K prefill, decode and two historical follow-ups in the unified backend."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
import ast
import gc
import inspect
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from experiments.pilot.assets import HASHES,CORPUS
from experiments.pilot.common import compare,load_py,session,telemetry
from . import attention_scope as scope
from .build import HERE,RESULTS
from .kv_git import Git,HistoricalPages
from .kv_git_build import BEFORE,AFTER,DIR,read,save,sha
from .kv_history import FILES as HIST
from .long_design import (MODELS,ARMS,GRID,GEOMETRY,TAGS,HISTORY,UNIFIED,LENGTH,grid,
                          requests,tiles,verify)
from .native_build import git
from .request import stage
from .site_assets import language_model,model_info

FILES=HIST+scope.CODE+[str(HERE/f) for f in (
    "LONG.md","long_tags.csv","long_design.py","long_docs.csv","long_history.csv","long_prompt.py","request.py")]
PHYSICAL={"old":"old","aa":"old",**{a:"new" for a in GRID[2:]}}


def without_imports(text):
    tree=ast.parse(text)
    tree.body=[x for x in tree.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
    return ast.dump(tree)


def confirm_tags(texts):
    writer=read(BEFORE,"csrc/cache_kernels.cu")
    for name,commit in TAGS.items():
        assert read(commit,"csrc/cache_kernels.cu")==writer
        if name=="old":
            for key in ("prefix_prefill","chunked_prefill_paged_decode"):
                op="vllm/attention/ops/"+key+".py"
                tagged=read(commit,op)
                if key=="chunked_prefill_paged_decode":
                    s="total_num_seq = query.shape[0]"
                    assert tagged.count(s)==1 and tagged.index("if use_custom:")<tagged.index(s)
                    tagged=tagged.replace(s,"total_num_seq = block_table.shape[0]")
                assert without_imports(read(BEFORE,op))==without_imports(tagged)
            backend="vllm/v1/attention/backends/triton_attn.py"
            assert read(commit,backend)==read(BEFORE,backend)
        elif name=="causal":
            assert without_imports(read(commit,UNIFIED))==without_imports(texts[name])
        else:
            assert read(commit,UNIFIED)==texts[name]


def sources():
    assert (HISTORY["16828"]["before"],HISTORY["16828"]["after"])==(BEFORE,AFTER)
    for k,v in HISTORY.items():
        if k.startswith("issue"):
            continue
        assert git("vllm","rev-parse",v["after"]+"^1").strip()==v["before"]
        if k!="16828":
            assert git("vllm","diff","--name-only",v["before"],v["after"]).strip()==UNIFIED
    original=read(AFTER,UNIFIED)
    target="num_blocks = cdiv_fn(seq_len, BLOCK_SIZE)"
    assert original.count(target)==1 and "BLOCK_M = 16" in original
    modified=original.replace(target,
        "num_blocks = cdiv_fn(tl.minimum(seq_len, context_len + (q_block_local_idx + 1) * BLOCK_Q), BLOCK_SIZE)")
    split=read(HISTORY["19152"]["after"],UNIFIED)
    assert split==read(HISTORY["20308"]["before"],UNIFIED)
    result=dict(new=original,skip=modified,before_split=read(HISTORY["19152"]["before"],UNIFIED),
                split=split,causal=read(HISTORY["20308"]["after"],UNIFIED),
                tag090=read(TAGS["tag090"],UNIFIED))
    confirm_tags(result)
    return result


class Follow:
    """Keep the V1 adapter and CUDA writers fixed across unified variants."""
    def __init__(self,cpu=False):
        self.git=Git(cpu=cpu)
        self.fns={}
        self.hashes={}
        for name,text in sources().items():
            self.hashes[name]=sha(text)
            if name=="new":
                self.fns[name]=self.git.new
                continue
            path=DIR/"long"/(name+".py")
            save(path,text)
            self.fns[name]=load_py("vllm.attention.ops.long_"+name,path).unified_attention
        self.forward=self.git.dispatch["new"].__globals__
        assert self.forward["unified_attention"]==self.fns["new"]

    @contextmanager
    def use(self,name):
        if name in ("old","aa","new"):
            yield
        else:
            with patch.dict(self.forward,{"unified_attention":self.fns[name]}):
                yield


class Launch:
    def __init__(self,fn,seen):
        self.fn,self.seen=fn,seen

    def __getitem__(self,grid):
        launch=self.fn[grid]
        def execute(*args,**kw):
            self.seen.append(dict(kernel=self.fn.__name__,grid=list(grid),
                                  bq=kw.get("BLOCK_Q"),segments=kw.get("NUM_SEGMENTS_PER_SEQ")))
            return launch(*args,**kw)
        return execute


@contextmanager
def trace(api,name,observed):
    if name in ("old","aa"):
        yield
        return
    space=inspect.unwrap(api.fns[name]).__globals__
    hooks={k:Launch(space[k],observed) for k in ("kernel_unified_attention_2d",
           "kernel_unified_attention_3d","reduce_segments") if k in space}
    with patch.dict(space,hooks):
        yield


def gold(q,k,v):
    h,kv=q.shape[1],k.shape[1]
    t,n=k.size(0),q.size(0)
    left,right=[x.float().transpose(0,1).repeat_interleave(h//kv,dim=0) for x in (k,v)]
    # Slice only the query axis to avoid allocating a dense 32 x 8192 x 8192 tensor.
    out=[]
    for start in range(0,n,128):
        qf=q[start:start+128].float().transpose(0,1)
        scores=qf@left.transpose(1,2)
        scores.mul_(q.shape[-1]**-.5)
        unavailable=torch.ones(qf.size(1),t,dtype=torch.bool,device=q.device).triu(t-n+start+1)
        scores.masked_fill_(unavailable,-torch.inf)
        out.append((scores.softmax(-1)@right).transpose(0,1))
    return torch.cat(out)


def point(run,api,spec,buffers):
    h,kv,d,t,n=[spec[k] for k in ("heads","kv","d","length","chunk")]
    q,k,v=[x[:t,:c,:d].contiguous() for x,c in zip(buffers,(h,kv,kv))]
    q=q[-n:]
    model=NS(dtype=q.dtype,config=NS(num_hidden_layers=1,num_key_value_heads=kv,num_attention_heads=h),
             model=NS(layers=[NS(self_attn=NS(head_dim=d))]))
    cache=HistoricalPages(model,t,n,git=api.git)
    cache.load([(k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0))])
    reference=gold(q,k,v)

    def op(name):
        with api.use(name):
            return cache.invoke(api.git.operators,0,PHYSICAL[name],q,k[-n:],v[-n:],True)

    for arm in run.order(GRID):
        observed=[]
        with trace(api,arm,observed):
            y=op(arm)
        z=compare(y.float(),reference.float())
        run.write("dispatch",arm=arm,kernels=observed,correct=z,estimate=tiles(t,n,h,kv))
    graphs=run.capture({a:partial(op,a) for a in GRID},"operator",warm=1)
    for replay,_ in graphs.values():
        replay()
    outputs={a:y for a,(_,y) in graphs.items()}
    report(run,outputs,reference,phase="operator")
    run.bench({a:r for a,(r,_) in graphs.items()},"operator",blocks=21,prep="evict",warm=1)


def report(run,outputs,reference,phase):
    threshold=.002 if phase=="operator" else .005
    for a,y in outputs.items():
        peer={"aa":"old","skip":"new","causal":"split","split":"before_split"}.get(a,"old")
        anchor,pair=compare(y.float(),reference.float()),compare(y,outputs[peer])
        ok=anchor["finite"] and anchor["rel_l2"]<=threshold
        if a=="aa":
            ok=ok and pair["exact"]
        if a=="skip":
            ok=ok and pair["finite"] and pair["rel_l2"]<=threshold
        run.write("check",phase=phase,arm=a,peer=peer,pair=pair,anchor=anchor,valid=ok,
                  top=torch.equal(y.argmax(-1),reference.argmax(-1)) if phase=="model" else None)


def mechanism(run,api,args):
    buffers=[torch.randn((LENGTH,32,128),device="cuda",dtype=torch.float16) for _ in range(3)]
    cells=list(enumerate(grid()))
    if args.smoke:
        cells=[cells[i] for i in (0,2,10,14,15,31,47,56,63)]
    for j,c in run.order(cells):
        run.tags=dict(model="grid",run=args.run,index=j,**c)
        print(run.tags,flush=True)
        point(run,api,c,buffers)
        gc.collect()


def complete(run,api,args):
    key=args.model
    net=language_model(key,torch.float16).cuda()
    assert net.config.max_position_embeddings>=LENGTH
    pages=HistoricalPages(net,LENGTH,LENGTH,git=api.git)
    assert (net.config.num_attention_heads,pages.heads,pages.d)==GEOMETRY[key]
    job=stage(LENGTH,LENGTH)
    docs=list(requests(key,args.run))
    run.write("cases",metadata=model_info(key),corpus=CORPUS,data=HASHES["data.zip"],
              docs=[(doc,sha1) for doc,sha1,_ in docs],layers=pages.n)
    job.ids.copy_(torch.tensor([docs[0][2]],device="cuda"))

    def reset(name,x):
        for layer in pages.backing:
            layer[PHYSICAL[name]].fill_(x)

    def execute(name):
        with api.use(name):
            values=scope.forward(net,job.ids,job.position,job.mask,pages,api.git.operators,
                                 [PHYSICAL[name]]*pages.n)
            return values,values.argmax(-1)

    for arm in ("old","new"):
        reset(arm,0)
    graphs=run.capture({a:partial(execute,a) for a in ARMS},"model",warm=1)
    for j,(_,_,ids) in enumerate(docs[:1] if args.smoke else docs):
        run.tags=dict(model=key,run=args.run,request=j)
        job.ids.copy_(torch.tensor([ids],device="cuda"))
        reference=net(input_ids=job.ids,use_cache=False,logits_to_keep=1).logits
        for arm in run.order(ARMS):
            reset(arm,.375 if arm in ("aa","skip") else -.25)
            replay,(y,top)=graphs[arm]
            replay()
            assert torch.equal(y.argmax(-1),top)
        report(run,{a:t[0] for a,(_,t) in graphs.items()},reference,"model")
        run.bench({a:r for a,(r,_) in graphs.items()},"model",blocks=7,warm=1)
        print(run.tags,flush=True)


@torch.inference_mode()
def main(args):
    verify()
    seed=875621+args.run*100+(*MODELS,"grid").index(args.model)
    path=args.out/f"{args.model}-{args.run}.jsonl.gz"
    with session(path,seed,FILES) as run:
        api=Follow()
        run.tags=dict(model=args.model,run=args.run)
        run.write("configuration",history=HISTORY,tags=TAGS,base=api.git.hashes,sources=api.hashes,smoke=args.smoke)
        (mechanism if args.model=="grid" else complete)(run,api,args)
        run.write("complete",hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--model",choices=(*MODELS,"grid"),required=True)
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"long_prompt")
    main(p.parse_args())
