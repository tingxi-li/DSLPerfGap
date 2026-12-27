"""K2e. Only LayerNorm weights and biases acquire the two real offsets."""
from argparse import ArgumentParser
from functools import partial
import gc
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from experiments.pilot.vision_assets import CORPUS_HASH
from .aten import fingerprint,load
from .build import HERE,RESULTS
from .checkpoint_forward_design import (ARMS,BLOCKS,LAYOUTS,coordinate,frame,layout,models,
                                        ordering,seed,select,verify_plans)
from .family import FILES as FAMILY
from .family_assets import info,network,resources,verify
from .family_call import Deploy
from .family_frame import selected
from .flat_assets import indices
from .flat_call import graph,score,mod
from .flat_design import CHANGE,TOL
from .site_assets import images

FILES=(*FAMILY,"checkpoint_forward_design.py","checkpoint_forward.py","CHECKPOINT_FORWARD.md",
       "checkpoint_layout.py","checkpoint_report.py","checkpoint_files.csv","checkpoint_coordinates.csv",
       "flat_sites.csv","flat_resources.csv","CHECKPOINT_LAYOUT.md","CHECKPOINT_HEADER.md")


class Placement(Deploy):
    def __init__(self,net,key,ops):
        super().__init__(net,key,ops)
        cfg=coordinate(key)
        path=verify(key)
        assert resources(key)[-1]["sha256"]==cfg["sha"]
        host=torch.from_file(str(path),shared=False,size=cfg["size"],dtype=torch.uint8)
        # Copy after the header. Views start at aligned element addresses and
        # can use the original byte offsets of the on-disk payload.
        self.storage=host[cfg["header"]:].to(device="cuda")
        assert self.storage.data_ptr()%16==0 and self.storage.storage_offset()==0
        self.cfg=cfg["vectors"]
        self.buffers={"reg":{},"payload":{}}
        for name,v in self.cfg.items():
            p=self.book.orig[name]
            f=self.storage[v["start"]:v["end"]].view(torch.float32)
            q=self.book.flat[name]
            assert f.data_ptr()==self.storage.data_ptr()+v["start"]
            assert p.shape==f.shape==q.shape==(v["width"],)
            assert torch.equal(p,f) and torch.equal(q,f)
            assert mod(f)==v["payload"] and mod(q)==v["reg"]
            self.buffers["reg"][name]=q
            self.buffers["payload"][name]=f

    def place(self,mode):
        self.mode=mode
        tensors=self.book.orig if mode=="native" else self.buffers[mode]
        for name,p in self.book.params.items():
            if name in self.cfg:
                p.data=tensors[name]
                assert p.data_ptr()==tensors[name].data_ptr()
            else:
                assert p.data_ptr()==self.book.orig[name].data_ptr()

    def set(self,arm):
        self.place(layout(arm))
        self.selected={n:self.ops[select(arm,mod(m.weight) or mod(m.bias))] for n,m in self.modules.items()}

    def stock_output(self,x,mode):
        self.place(mode)
        self.selected=None
        return self.net(x)

    def call(self,n,x):
        m=self.modules[n]
        if self.selected is None:
            return self.stock[n](x)
        post=x.contiguous()
        if self.record is not None:
            cfg=self.expected[n]
            assert x.shape[-1]==int(cfg["width"]) and m.eps==float(cfg["eps"])
            assert x.dtype==m.weight.dtype==m.bias.dtype==torch.float32
            assert mod(m.weight)==self.cfg[n+".weight"][self.mode]
            assert mod(m.bias)==self.cfg[n+".bias"][self.mode]
            self.record.append(dict(name=n,shape=list(x.shape),stride=list(x.stride()),mod=mod(x),
                                    contiguous=x.is_contiguous(),postmod=mod(post),
                                    wmod=mod(m.weight),bmod=mod(m.bias)))
        return self.selected[n](post,m.weight,m.bias,0,m.eps)[0]

    def intact(self):
        return self.book.intact() and all(torch.equal(v,self.book.orig[n])
               for n,v in self.buffers["payload"].items())


def sample(run,d,x,im,i,ids,calls,z,plans,smoke):
    run.tags["request"]=i
    x.copy_(im)
    token=fingerprint(x)
    refs={l:d.stock_output(x,l) for l in ("native",*LAYOUTS)}
    assert all(y.shape==(1,1000) for y in refs.values())
    direct={}
    order=run.order(ARMS)
    for a in order:
        direct[a],trace=d.trace(a,x)
        assert trace==plans[layout(a)]
        calls[a]()
    assert all(torch.equal(direct[a],z[a]) for a in ARMS)
    assert all(torch.equal(direct[k+"_aa"],direct[k+"_old"]) for k in LAYOUTS)
    qs={}
    for a,t in direct.items():
        l=layout(a)
        qs[a]={tag:score(t,ref,"fp32") for tag,ref in (("own",direct[l+"_old"]),
              ("native",refs["native"]),("stock",refs[l]))}
    run.write("output",order=order,ids=ids,sha=token,hashes={k:fingerprint(t) for k,t in direct.items()},
              refs={k:fingerprint(t) for k,t in refs.items()},exact=True,checks=qs)
    if smoke:
        for a in ARMS:
            calls[a]()
    else:
        run.bench(calls,"full",blocks=BLOCKS)
    assert all(torch.equal(direct[a],z[a]) for a in ARMS) and token==fingerprint(x)
    valid=all(v["accepted"] for group in qs.values() for v in group.values())
    run.write("check",exact=True,intact=True,valid=valid)
    run.tags.pop("request")
    return valid


def model(run,key,r,smoke,ops):
    start=sync_time()
    net=network(key)
    ids=indices(r,1)
    preset=selected()[key]
    prep,imageset=images(net,ids,int(preset["pixels"]))
    d=Placement(net.cuda(),key,ops)
    seq=[0] if smoke else ordering(key,r)
    run.tags=dict(model=key,run=r,batch=1)
    run.write("model",frame=preset,info=info(key),data=resources(key),preprocess=prep,requests=seq,
              record=coordinate(key),same_others=True,intact=True)
    x=imageset[0].to(device="cuda").clone()
    with d.activate():
        plans={l:d.trace(l+"_old",x)[1] for l in LAYOUTS}
        calls,z,nodes={},{},{}
        order=run.order(ARMS)
        for arm in order:
            d.set(arm)
            calls[arm],z[arm],nodes[arm]=graph(partial(d.net,x))
        paths=verify_plans(key,plans,nodes)
        run.write("graphs",order=order,plans=plans,nodes=nodes,paths=paths)
        failed=[i for i in seq if not sample(run,d,x,imageset[i],i,ids[i],calls,z,plans,smoke)]
    assert d.intact()
    sec=sync_time()-start
    run.write("end",seconds=sec,failures=failed,hw=telemetry(),intact=True)
    print("Weights",key,r,round(sec,2),"s",failed,flush=True)
    run.tags={}
    return len(failed)


@torch.no_grad()
def main(folder,r,smoke):
    builds,ops=load(CHANGE)
    with session(folder/f"files-{r}.jsonl.gz",seed(r),[HERE/k for k in FILES]) as run:
        run.write("configuration",run=r,smoke=smoke,builds=builds,selection=frame(),batch=1,blocks=BLOCKS,
                  arms=ARMS,tolerance=TOL,corpus=CORPUS_HASH,
                  packages={k:version(k) for k in ("timm","safetensors","torchvision","pillow","pyarrow")})
        failures=0
        for k in models(r):
            gc.collect()
            torch.cuda.empty_cache()
            failures+=model(run,k,r,smoke,ops)
        run.write("complete",failures=failures)
        print("Complete",r,failures,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=RESULTS/"checkpoint_forward")
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--smoke",action="store_true")
    opt=cli.parse_args()
    assert not opt.smoke or opt.out.resolve()!=(RESULTS/"checkpoint_forward").resolve()
    main(opt.out,opt.run,opt.smoke)
