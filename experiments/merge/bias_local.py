"""Profile the actual indexing calls that survive into a model's forward graph."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.pilot.common import session,sync_time,telemetry
from .bias_base import FILES,TYPES,prepare
from .bias_call import launch,observe
from .bias_design import LOCAL,PREP,check,dtype_order,models,seed,site_order,sites
from .bias_nodes import local_checks
from .build import HERE,RESULTS
from .burst import capture
from .framework_data import guard
from .vision_ops import pretrained

CODE=FILES+("bias_local.py","bias_nodes.py","geometry_check.py","burst.py","burst_design.py","framework_data.py")
ROOT=RESULTS/"bias_local"


def measure(run,c,inputs,ref,smoke):
    start=sync_time()
    x,z,y=inputs
    guards=[]
    tables,indices=(guard(t,guards).copy_(t) for t in (x,z))
    outputs={a:guard(y,guards) for a in LOCAL}
    calls={a:launch(tables,indices,outputs[a],c,a) for a in LOCAL}

    def poison():
        for v in outputs.values():
            v.fill_(torch.nan)

    def compare(stage):
        match={a:torch.equal(t,y) for a,t in outputs.items()}
        same=torch.equal(tables,x) and torch.equal(indices,z)
        valid=all(bool((torch.cat([g for g in guards if g.dtype==dt])==25).all())
                  for dt in sorted({s.dtype for s in guards},key=str))
        run.write("check",stage=stage,same=same,guards=valid,match=match)
        assert valid and same and all(match.values())

    run.write("site",call=c,hashes=ref)
    poison()
    for a in run.order(LOCAL):
        calls[a]()
    compare("direct")
    traces={}
    graphs={}
    for phase in run.order(PREP):
        poison()
        ns,gs={},{}
        for a in run.order(LOCAL):
            gs[a],ns[a]=capture(calls[a],PREP[phase][1])
            gs[a]()
        compare("capture_"+phase)
        graphs[phase],traces[phase]=gs,ns
    local_checks(c,traces)
    run.write("setup",traces=traces,elapsed=sync_time()-start)
    if not smoke:
        for phase in run.order(PREP):
            prep,n=PREP[phase]
            poison()
            run.bench(graphs[phase],phase,blocks=31,prep=prep,calls=n)
            compare("finish_"+phase)
    run.write("finish",elapsed=sync_time()-start)


def trial(run,key,r,images,dtype,smoke):
    net=pretrained(key).to(device="cuda",dtype=TYPES[dtype])
    x=images[0][:1].to(device="cuda",dtype=TYPES[dtype])
    run.tags=dict(model=key,run=r,dtype=dtype)
    ref,saved,hashes,warm=observe(net,x,key,first=True,verify_warm=True)
    run.write("observed",initial=len(saved),warm=warm,hashes=hashes,shape=list(ref.shape))
    for pos,i in enumerate(site_order(key,r,dtype)):
        run.tags.update(site=i,pos=pos)
        measure(run,sites(key)[i],saved[i],hashes[i],smoke)
    run.tags={}
    print(key,r,dtype,"initial",len(saved),"warm",warm,flush=True)


@torch.no_grad()
def main(key,r,smoke,folder):
    if smoke:
        assert folder.resolve()!=ROOT.resolve()
        r=3
    check()
    with session(folder/f"{key}-{r}.jsonl.gz",seed(key,r,"local"),[str(HERE/f) for f in CODE]) as run:
        xs=prepare(run,key,r,smoke)
        for dtype in dtype_order(key,r,"local"):
            trial(run,key,r,xs,dtype,smoke)
        run.write("complete",sites=len(sites(key)),hw=telemetry())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=models(),required=True)
    p.add_argument("--run",type=int,choices=range(3),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT)
    a=p.parse_args()
    main(a.model,a.run,a.smoke,a.out)
