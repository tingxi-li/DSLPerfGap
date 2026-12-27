"""Recapture #8925 inputs and test a translation-only intervention. No timings."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchvision

from experiments.pilot.common import session,telemetry
from .build import HERE,RESULTS
from .nms_assets import initialize,tensor
from .nms_build import libraries
from .nms_cap import CODE,interventions
from .nms_cap_plan import HIGH
from .nms_cases import sites
from .nms_models import STOCK,configure,forward_with_trace
from .nms_offset_plan import STUDIES,SEED,plan
from .nms_runtime import fingerprint,input_record,table

FILES=(*CODE,"NMS_OFFSET.md","nms_offset_plan.py","nms_offset.py")


def overlap(boxes,i,idx):
    v=boxes[idx].astype(np.float64)
    y=boxes[i].astype(np.float64)
    area=np.prod(v[:,2:]-v[:,:2],axis=1)
    inner=np.prod(np.maximum(np.minimum(v[:,2:],y[2:])-np.maximum(v[:,:2],y[:2]),0),axis=1)
    total=area+np.prod(y[2:]-y[:2])-inner
    return np.divide(inner,total,out=np.zeros_like(inner),where=total>0)


def witness(fn,args,shifted,offsets,old,new):
    boxes,scores,labels,th=args
    a,b,l,s=[v.cpu().numpy() for v in (boxes,shifted,labels,scores)]
    x,y=set(old.tolist()),set(new.tolist())
    order=np.argsort(-s,kind="stable").tolist()
    k,i=next((k,i) for k,i in enumerate(order) if (i in x)!=(i in y))
    eligible=np.array([v for v in order[:k] if v in x and v in y and l[i]==l[v]],dtype=np.int64)
    result=dict(first=i,rank=k,score=float(s[i]),label=int(l[i]),old=int(i in x),new=int(i in y),
                offset=float(offsets[i]),eligible=len(eligible),found=False,tried=0)
    if not len(eligible):
        return result
    distance=np.minimum(*(np.abs(overlap(v,i,eligible)-th) for v in (a,b)))
    for n,t in enumerate(np.lexsort((eligible,distance))[:16],1):
        j=int(eligible[t])
        ids=torch.tensor([j,i],dtype=torch.long,device=scores.device)
        before=fn(boxes[ids],scores[ids],th).tolist()
        after=fn(shifted[ids],scores[ids],th).tolist()
        result["tried"]=n
        if before!=([0,1] if i in x else [0]) or after!=([0,1] if i in y else [0]):
            continue
        result.update(found=True,prior=j,prior_score=float(s[j]),original=a[[j,i]].tolist(),
                      translated=b[[j,i]].tolist(),before=before,after=after)
        break
    return result


def measure(args,functions,limit):
    boxes,scores,groups,th=args
    assert 5000<len(boxes)<=25000
    oracle=STOCK(*args).cpu().numpy()
    y=functions["gpu5"](*args).cpu().numpy()
    b=functions["gpu25"](*args).cpu().numpy()
    # Same expressions as the landed FP32 wrapper. Never re-compute the offset for a pair.
    maximum=boxes.max()
    offsets=groups.to(boxes)*(maximum+torch.tensor(1).to(boxes))
    shifted=boxes+offsets[:,None]
    moved=functions["dloop"](shifted,scores,groups,th).cpu().numpy()
    direct=functions["device"](shifted,scores,th).cpu().numpy()
    assert np.array_equal(direct,b)
    def eq(z):
        return dict(retained=len(z),indices=fingerprint(z),
                    ordered=np.array_equal(z,b),same_set=np.array_equal(np.sort(z),np.sort(b)),
                    prefix=np.array_equal(z[:limit],b[:limit]))
    info=input_record(args,oracle)
    delta=set(y.tolist())^set(b.tolist())
    fields=dict(info=info,maximum=float(maximum),stock=eq(oracle),old=eq(y),new=eq(b),moved=eq(moved),
                direct=eq(direct),limit=limit,delta=len(delta))
    if delta:
        fields["pair"]=witness(functions["device"],args,shifted,offsets,y,b)
    return fields


def main(args):
    label=args.study
    out=args.out or RESULTS/"nms_offset"
    if args.smoke and out.resolve()==(RESULTS/"nms_offset").resolve():
        raise ValueError("Choose a separate --out for preflight")
    model="faster" if label=="cap" else label
    tasks=list(plan(label,args.smoke))
    tables,builds=libraries()
    functions=table(tables,("gpu5","gpu25","dloop","device"))
    net,transform=initialize(model)
    with torch.inference_mode(), session(out/f"{label}.jsonl.gz",SEED+STUDIES.index(label),
                                        [HERE/p for p in FILES]) as run:
        net.cuda()
        run.tags=dict(study=label,model=model,smoke=args.smoke)
        run.write("libs",builds=builds,torchvision=torchvision.__version__,requests=len(tasks))
        calls=0
        for j,(image,cfg,observations,_) in enumerate(tasks):
            x=tensor(image,transform).cuda()
            if label!="cap":
                configure(model,net,cfg)
            else:
                net.rpn._pre_nms_top_n["testing"]=cfg
            fn=partial(net,[x])
            _,source=forward_with_trace(fn,[STOCK]*len(sites(model)))
            bank={pos:pair[0] for pos,pair in zip(sites(model),source,strict=True)}
            if label=="cap" and cfg==HIGH:
                bank.update(interventions(bank["rpn"],image["slot"]))
            active={p for p,t in bank.items() if 5000<len(t[0])<=25000}
            assert args.smoke or active==set(observations)
            run.write("input",image=image,config=cfg,tensor=fingerprint(x.cpu().numpy()),hw=telemetry())
            for p in sorted(active):
                limit=(net.rpn.post_nms_top_n() if p.startswith("rpn") else
                       net.roi_heads.detections_per_img if p=="roi" else net.detections_per_img)
                obs=measure(bank[p],functions,limit)
                run.write("probe",phase=p,**obs)
                calls+=1
            del source,bank,x,fn
            run.write("end_input",hw=telemetry())
            print(label,j+1,"/",len(tasks),image["image_id"],calls,flush=True)
    print("Complete",label,calls)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--study",choices=STUDIES,required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--out",type=Path)
    main(cli.parse_args())
