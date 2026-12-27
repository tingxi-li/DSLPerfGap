"""NF4 full-model comparisons with the two complete historical dispatchers."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
import gc
import math
from pathlib import Path
import statistics as st
from unittest.mock import patch

import torch

from experiments.pilot.assets import CORPUS, HASHES
from experiments.pilot.common import compare, session, sync_time, telemetry
from .bnb_pair import load_both
from .build import HERE, RESULTS
from .decode_step import Step, select
from .lm_scope import Prefill
from .site_assets import language_model, model_info, text_rows
from .site_report import priorities
from .stats import data, pair

MODELS = {1746: ("tiny", "qwen"), 1949: ("tiny", "qwen", "q3", "smol17")}
CASES = (1,2,4,5,16,32,64,128,512)
PROBE = (1,4,128)
SYNC = (1,4,16,128)
FILES = ("bnb_scope.py", "bnb_pair.py", "bnb_build.py", "BNB.md", "models.py",
         "lm_scope.py", "decode_step.py", "site_assets.py", "site_report.py", "design.py",
         "replication_frame.py", "resources.csv", "locked.sh")
SITES = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")


class System:
    def __init__(self, net, libs, pr):
        self.net, self.libs, self.pr = net, libs, pr
        self.modules = {k:v for k,v in net.named_modules() if k.startswith("model.layers.")
                        and k.split(".")[-1] in SITES and isinstance(v,torch.nn.Linear)}
        layers=net.config.num_hidden_layers
        assert len(self.modules) == layers*len(SITES)
        self.weights = {}
        self.represent = set()
        self.signatures = []
        self.order = []
        for key, m in self.modules.items():
            assert m.weight.dtype==torch.float16 and m.weight.size(1)%64==0
            values = {}
            for name, pkg in self.libs.items():
                values[name] = pkg.functional.quantize_4bit(
                    m.weight,blocksize=64,compress_statistics=False,quant_type="nf4")
            q1,s1=values["old"]
            q2,s2=values["new"]
            assert s1.shape==s2.shape==m.weight.shape and not s1.nested and not s2.nested
            for (a,b) in ((s1.absmax,s2.absmax),(s1.code,s2.code),(q1,q2)):
                assert a.dtype==b.dtype and torch.equal(a,b), (key,a.shape,b.shape)
            self.weights[key]=values
            old=self.reconstruct(key, "old")
            new=self.reconstruct(key, "new")
            assert old.dtype==new.dtype==torch.float16 and old.shape==m.weight.shape and torch.equal(old,new)
        self.inputs={}

    def reconstruct(self, key, arm):
        q,state=self.weights[key][arm]
        return self.libs[arm].functional.dequantize_4bit(q,quant_state=state)

    def projection(self, key, arm, x):
        q,state=self.weights[key][arm]
        b=q if arm=="new" and self.pr==1949 else q.t()
        return self.libs[arm].matmul_4bit(x,b,quant_state=state,bias=self.modules[key].bias)

    @contextmanager
    def replaced(self, plan, mode=None):
        def wrap(key):
            arm=plan.get(key,"old")
            def call(x):
                if mode=="trace":
                    self.order.append(key)
                    m=self.modules[key]
                    desc=(tuple(x.shape), tuple(x.stride()), tuple(m.weight.shape), m.bias is not None)
                    if desc not in self.signature_map:
                        ix=len(self.signature_map)
                        self.signature_map[desc]=ix
                        self.represent.add(key)
                        self.signatures.append(dict(index=ix,shape=desc[0],stride=desc[1],
                            weight=desc[2],bias=desc[3],width=m.in_features,size=m.weight.numel(),
                            count=0,sites=[],dtype="fp16 x nf4"))
                    node=self.signatures[self.signature_map[desc]]
                    node["count"]+=1
                    node["sites"].append(key)
                if mode and key in self.represent:
                    self.inputs[key]=x.clone(memory_format=torch.preserve_format)
                    assert self.inputs[key].stride()==x.stride(), (key,self.inputs[key].stride(),x.stride())
                return self.projection(key,arm,x)
            return call
        with ExitStack() as stack:
            for k,v in self.modules.items():
                stack.enter_context(patch.object(v,"forward",wrap(k)))
            yield

    def forward(self, step, plan, mode=None):
        with self.replaced(plan,mode):
            return step()

    def trace(self, step):
        self.signature_map={}
        self.order,self.signatures=[],[]
        self.represent.clear()
        self.inputs.clear()
        self.forward(step,{},"trace")
        assert set(self.order)==set(self.modules) and len(self.order)==len(self.modules)
        n=len(self.order)
        for node in self.signatures:
            key=node["sites"][0]
            node["old"],node["new"]=[self.dispatch(key,a) for a in ("old","new")]
        def first(k):
            return {name:"new" for name in self.order[:k]}
        return dict(old={},aa={},first=first(1),quarter=first(math.ceil(n/4)),
                    half=first(math.ceil(n/2)),all=first(n))

    def dispatch(self,key,arm):
        calls = []
        lib=self.libs[arm].cextension.lib
        names={"dequant":"cdequantize_blockwise_fp16_nf4", "gemv":"cgemm_4bit_inference_naive_fp16"}
        if self.pr==1949 and arm=="new":
            names["custom"]="cgemm_4bit_fp16"
        def count(name,fn):
            def inner(*args):
                calls.append(name)
                return fn(*args)
            return inner
        with ExitStack() as stack:
            for name,symbol in names.items():
                stack.enter_context(patch.object(lib,symbol,count(name,getattr(lib,symbol))))
            self.projection(key,arm,self.inputs[key])
        assert len(calls)==1,(key,arm,calls)
        return calls[0]


def validate(run, arm, y, old, ref, phase, j, index=None):
    a,b=compare(y,old),compare(y,ref)
    eps=.005 if phase=="op" else .02
    if phase=="full":
        for d,t in ((a,old),(b,ref)):
            d.update(same_top1=int(y.argmax(-1).eq(t.argmax(-1)).sum()),predictions=y.size(0))
    passed=a["finite"] and (a["exact"] if run.tags["pr"]==1746 else a["rel_l2"]<=eps)
    if phase=="op":
        passed=passed and b["finite"] and b["rel_l2"]<=eps
    run.write("check",phase=phase,request=j,index=index,arm=arm,passed=passed,pair=a,reference=b,
              anchor_ok=b["finite"] and b["rel_l2"]<=eps)
    return passed


def update(step,ids,sys):
    with sys.replaced({}):
        dynamic=step.update(ids)
    step.poison()
    old=sys.forward(step,{},mode="collect")
    return dynamic,old


def local(run,sys,step,batch):
    graphs={}
    for i,node in enumerate(sys.signatures):
        key=node["sites"][0]
        x=sys.inputs[key].clone(memory_format=torch.preserve_format)
        run.tags["index"]=i
        g=run.capture({a:partial(sys.projection,key,"old" if a=="aa" else a,x)
                       for a in ("old","aa","new")},"op")
        del run.tags["index"]
        graphs[i]=(g,key,x,sys.reconstruct(key,"old"))
    scores=defaultdict(list)
    ok=defaultdict(list)
    for j,ids in enumerate(batch):
        update(step,ids,sys)
        for i in run.order(graphs):
            g,key,x,w=graphs[i]
            x.copy_(sys.inputs[key])
            ref=torch.nn.functional.linear(x,w,sys.modules[key].bias)
            for fn,_ in g.values():
                fn()
            for arm,(_,y) in g.items():
                ok[i].append(validate(run,arm,y,g["old"][1],ref,"op",j,i))
            for prep in run.order(("evict","repeat")):
                values=run.bench({a:v[0] for a,v in g.items()},"op",request=j,index=i,prep=prep,blocks=31)
                if prep=="evict":
                    scores[i].append(pair(values["old"],values["new"]))
    return {i:dict(ratio=st.median(y["ratio"] for y in items),
                   delta=st.median(y["delta"] for y in items),valid=all(ok[i]))
            for i,items in scores.items()}


def choose(nodes,scores):
    order=priorities(nodes)["volume"]
    choices=[i for i in order if scores[i]["valid"] and scores[i]["ratio"]<=1/1.05 and
             scores[i]["delta"]<=-1]
    return {name:{k:"new" for i in top if i in choices for k in nodes[i]["sites"]}
            for name,top in (("two",order[:2]),("select",order))}


def eager(run,sys,step,plan,graphs,j):
    arms=("old","aa","all")
    schedule=[run.order(arms) for _ in range(7)]
    result={a:[] for a in arms}
    last={}
    for row in schedule:
        for arm in row:
            step.poison()
            with sys.replaced(plan[arm]):
                t=sync_time()
                out=step()
                elapsed=sync_time()-t
            result[arm].append(elapsed*1e6)
            last[arm]=out
    checks={arm:compare(y,graphs[arm][1]) for arm,y in last.items()}
    run.write("wall",checks=checks,phase="eager",request=j,samples=result,order=schedule,hw=telemetry())


def measure(run,sys,rows,batch,previous):
    step=Step(sys.net,batch[0]) if rows<=64 else Prefill(sys.net,batch[0])
    with sys.replaced({}):
        step.update(batch[0])
    t=sync_time()
    plan=sys.trace(step)
    cost=sync_time()-t
    nodes=sys.signatures
    scores=local(run,sys,step,batch)
    if previous is not None:
        assert previous["order"]==sys.order
        for i,node in enumerate(nodes):
            r=previous["signatures"][i]
            assert r["sites"]==node["sites"] and r["old"]==node["old"] and r["new"]==node["new"]
        calibration={int(i):s for i,s in previous["scores"].items()}
    else:
        calibration=scores
    plan.update(choose(nodes,calibration))
    if previous is not None:
        assert plan==previous["plan"]
    run.write("trace",order=sys.order,n=len(sys.order),signatures=nodes,unique=len(nodes),
              plan=plan,scores=scores,collect_s=cost)
    graphs=run.capture({a:partial(sys.forward,step,p) for a,p in plan.items()},"full")
    for j,ids in enumerate(batch):
        anchor=step.update(ids)
        dynamic,base=update(step,ids,sys)
        run.write("refresh",request=j,dynamic=compare(dynamic,base))
        for fn,_ in graphs.values():
            step.poison()
            fn()
        validate(run,"eager",base,graphs["old"][1],anchor,"full",j)
        for arm,(_,y) in graphs.items():
            validate(run,arm,y,graphs["old"][1],anchor,"full",j)
        run.bench({a:v[0] for a,v in graphs.items()},"full",request=j,blocks=11)
        if rows in SYNC:
            eager(run,sys,step,plan,graphs,j)
    run.write("complete",peak=torch.cuda.max_memory_allocated(),hw=telemetry())


@torch.inference_mode()
def main(args):
    assert args.model in MODELS[args.pr]
    name=f"{args.pr}-{args.model}"
    path=args.out/f"{name}-{args.run}.jsonl.gz"
    previous={}
    if args.run:
        raw=data(args.out/f"{name}-0.jsonl.gz")
        assert raw[1]["smoke"]==args.smoke
        previous={max(x["batch"],x["size"]):x for x in raw if x["kind"]=="trace"}
    seed=901205+args.run*10000+args.pr+MODELS[args.pr].index(args.model)
    count=1 if args.smoke else 6
    with session(path,seed,[str(HERE/f) for f in FILES]) as run:
        libs,meta=load_both(args.pr)
        net=language_model(args.model,torch.float16).cuda()
        labels,prompt=text_rows(args.model,args.run,count,1,512,reserve=56,stride=8)
        run.tags=dict(pr=args.pr,op="nf4",model=args.model,run=args.run)
        run.write("configuration",libraries=meta,metadata=model_info(args.model),smoke=args.smoke,
                  corpus=CORPUS,archive=HASHES["data.zip"],prefill=labels)
        system=System(net,libs,args.pr)
        run.write("packed",n=len(system.modules),equal=True)
        for m in run.order(PROBE if args.smoke else CASES):
            print("begin",name,m,flush=True)
            if m<=64:
                ids,batch=select(args.model,args.run,m,count)
                run.tags.update(size=1,batch=m)
                run.write("documents",labels=ids)
            else:
                batch=[x[:,:m] for x in prompt]
                run.tags.update(size=m,batch=1)
            torch.cuda.reset_peak_memory_stats()
            measure(run,system,m,batch,previous[m] if args.run else None)
            gc.collect()
            torch.cuda.empty_cache()
            print("complete",name,m,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=int,choices=(0,1,2))
    p.add_argument("--model",required=True)
    p.add_argument("--pr",type=int,required=True,choices=MODELS)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"bnb_scope")
    main(p.parse_args())
