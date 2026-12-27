"""Untimed control on the same two historical libraries used for #40941."""
from experiments.pilot.common import session,telemetry
import torch

from .build import HERE,RESULTS
from . import framework as fw
from .framework_data import guard,selection
from .neighbors_design import construct,input_seed

SEED=5087464
P=40941
ROOT=RESULTS/"topk_guard"
FILES=[HERE/k for k in (*fw.FILES,"TOPK_GUARD.md","topk_guard.py","neighbors_design.py",
                        "neighbors_grid.csv","author_order_plan.csv")]


def audit(run,c,slot,stream,handle):
    torch.manual_seed(input_seed(P,slot))
    feed,want,_=selection(c,"cuda")
    x=feed["x"]
    n,k=c["n"],c["k"]
    order=x.argsort(descending=True)
    assert torch.equal(order[:,:k],want["a"])
    assert torch.equal(x.gather(1,order),n//2-torch.arange(n,device="cuda").reshape(1,n).float())
    holds=[]
    source=guard(x,holds)
    outputs,opaque,submit=fw.bind(c,dict(x=source),want,holds,stream,handle)
    run.write("input",slot=slot,seed=input_seed(P,slot),prefix=fw.stamp(feed),
              rank_to_column=order.flatten().tolist())
    for variant in run.order(["original","minus1","minus2"]):
        z=x.clone()
        if variant!="original":
            q={"minus1":-1,"minus2":-2}[variant]
            z.masked_fill_(z==q,q-.25)
        assert torch.equal(z.argsort(descending=True),order)
        source.copy_(z)
        gold=z.gather(1,want["a"])
        for name in run.order(fw.BASE):
            a,y=outputs[name]["a"],outputs[name]["y"]
            a.fill_(-128)
            y.fill_(float("nan"))
            submit[name]()
            torch.cuda.synchronize()
            valid=bool(((a>=0)&(a<n)).all())
            actual=z.gather(1,a.clamp(min=0,max=n-1))
            bad=torch.nonzero((y!=actual).flatten(),as_tuple=False).flatten().tolist()
            run.write("response",slot=slot,variant=variant,arm=name,indices=a.flatten().tolist(),
                      in_range=valid,unequal_values=int((y!=gold).sum()),unequal_indices=int((a!=want["a"]).sum()),
                      unequal_to_input=[(i,float(y[0,i]).hex()) for i in bad],intact=torch.equal(source,z),
                      guards=all(bool((v==25).all()) for v in holds))
    assert len(opaque)==3


@torch.inference_mode()
def main():
    with session(ROOT/"40941.jsonl.gz",SEED,FILES) as run:
        q=construct(P)[0][6]
        assert (q["index"],q["pr"],q["n"],q["k"],q["mode"])==(6,P,6667,5000,1)
        builds=[r for r in fw.manifest() if int(r["pr"])==P]
        assert len(builds)==2
        body=(fw.artifact(P,"old")/"operator.cu").read_text()
        assert "if ((*max).v == -static_cast<T>(1)) *is_empty = true;" in body
        stream=torch.cuda.current_stream().cuda_stream
        with fw.dnn(stream) as (handle,v):
            run.write("configuration",pr=P,case=q,builds=builds,cudnn=v)
            for j in range(71):
                audit(run,q,j,stream,handle)
                if j%10==0:
                    print("Verified calls through slot",j,flush=True)
            run.write("complete",calls=71*9,hw=telemetry())


if __name__=="__main__":
    main()
