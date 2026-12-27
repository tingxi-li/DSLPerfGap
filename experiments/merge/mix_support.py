"""Untimed numerical check on all Qwen2.5 mixed batches. No decision reclassification."""
from argparse import ArgumentParser
from pathlib import Path
import torch
import tvm_ffi

from experiments.pilot.common import session, telemetry
from .air import oracle, fidelity
from .build import RESULTS,HERE
from .mix_design import B, order, seed
from .mix_forward import CODE
from .mix_graphs import inputs, fingerprint
from .support_prefix import SCALE, STEPS, plan, threshold

FILES=CODE+[str(HERE/n) for n in ("mix_support.py","support_prefix.py","MIX_SUPPORT.md")]


def metrics(x,y):
    return ((x>0)!=(y>0)).sum(-1)


def summarize(probs,exact,z):
    stats={}
    assert probs.dtype==torch.float32
    for k,t in z.items():
        assert t.shape==probs.shape and torch.isfinite(t).all() and (t>=0).all()
        stats[k+"_size"]=(t>0).sum(-1)
        stats[k+"_xor"]=metrics(t,exact)
        stats[k+"_top"]=t.argmax(-1)==probs.argmax(-1)
        stats[k+"_mass"]=(t.sum(-1)-1).abs()
    return stats


def stream(op,x,step):
    p=threshold(step)
    return dict(reference=oracle(x,p),old=op.apply("old",x,p),new=op.apply("new",x,p))


def positions(x):
    order=x.sort(-1,descending=True).values
    scan=order.cumsum(-1)
    out=[]
    for i in STEPS:
        p=threshold(i)
        rank=(scan<p).sum(-1,keepdim=True)
        def select(rows,idx):
            return rows.gather(1,idx).squeeze(-1)
        a=select(scan,rank)
        b=torch.where(rank[:,0]==0,0.,select(scan,(rank-1).clamp_min(0)))
        assert (a>=p).all() and (b<p).all()
        out.append(dict(rank=rank[:,0],previous_fp=b,cross_fp=a,cutoff_fp=select(order,rank)))
    return order,out


def inspect(run,op,pair):
    logits=pair.logits
    x=logits.float().softmax(-1)
    assert torch.isfinite(x).all() and (x>=0).all() and x.shape[0]==16
    for f,(y,z) in pair.graphs.values():
        y.fill_(float("nan"))
        z.fill_(float("nan"))
        pair.clear()
        f()
        assert torch.equal(logits,y)
    log=pair.graphs
    run.write("replay",inputs=fingerprint(pair.static),logits=fingerprint(logits),probabilities=fingerprint(x),
              graph={a:pair.check(t,log["old"][1]) for a,(_,t) in log.items()})
    rev=x.flip(-1)
    sorted_x,scans=positions(x)
    certificates=[plan(v) for v in sorted_x.cpu().numpy()]
    for i,scan in zip(STEPS,scans,strict=True):
        values=[q[i] for _,q in certificates]
        thresholds=x.new_tensor([z["units"]/SCALE for z in values])
        exact=x>=thresholds[:,None]
        assert (exact.sum(-1).cpu().tolist()==[t["count"] for t in values])
        main=stream(op,x,i)
        reverse={k:v.flip(-1) for k,v in stream(op,rev,i).items()}
        if i==0:
            assert torch.equal(main["reference"],pair.gold)
            run.write("direct",checks={k:fidelity(main[k],log[k][1][1]) for k in ("old","new")})
        assert torch.equal(main["reference"]>0,x>=scan["cutoff_fp"][:,None])
        stats=summarize(x,exact,main)
        stats.update(oracle_old=metrics(main["old"],main["reference"]),
                     oracle_new=metrics(main["new"],main["reference"]),
                     old_new=metrics(main["old"],main["new"]))
        for label in main:
            stats[label+"_order"]=metrics(main[label],reverse[label])
            stats[label+"_rev_xor"]=metrics(exact,reverse[label])
            stats[label+"_rev_size"]=(reverse[label]>0).sum(-1)
        cpu={k:t.cpu().tolist() for k,t in {**scan,**stats}.items()}
        for j,row in enumerate(values):
            run.write("boundary",step=i,row=j,**row,decimal=certificates[j][0],
                      **{k:v[j] for k,v in cpu.items()})
    assert torch.equal(rev.flip(-1),x)


@torch.inference_mode()
def main(folder,r):
    dest=folder/f"qwen-{r}.jsonl.gz"
    with session(dest,seed("qwen",r),FILES) as run,tvm_ffi.use_torch_stream():
        cls,net,op,info,groups=inputs("qwen",r)
        run.tags=dict(model="qwen",run=r)
        run.write("design",**info,steps=STEPS,scale=SCALE)
        job=None
        for g in order("qwen",r):
            assert len(groups[g])==B
            for i,values in enumerate(groups[g]):
                run.tags.update(group=g,slot=i)
                if job is None:
                    job=cls(run,net,values,0,op)
                else:
                    job.update(values)
                inspect(run,op,job)
                assert fingerprint(values)==fingerprint(job.static)
            run.write("group_end",hw=telemetry())
            print("Support",r,g,flush=True)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path,default=RESULTS/"mix_support")
    args=cli.parse_args()
    main(args.out,args.run)
