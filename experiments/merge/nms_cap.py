"""Fresh Faster R-CNN images, isolated pre-NMS cap and matched proposal replays."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import torch
import torchvision
from torchvision.ops import boxes as box_ops

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .nms_assets import initialize, tensor
from .nms_build import libraries
from .nms_cap_plan import (FULL_ARMS, HIGH, LOCAL_ARMS, LOW, MODEL, SITES,
                           THRESHOLD, generator_seed, requests, seed, settings)
from .nms_models import PROTOCOL, STOCK, forward_with_trace, full, get, local
from .nms_runtime import fingerprint, table

CODE = (*PROTOCOL,"NMS_CAP.md","nms_cap_images.csv","nms_cap_plan.py","nms_cap.py",
        "nms_cap_report.py")


def interventions(args, slot):
    """Draw each altered coordinate once. Keep the captured order for unchanged tensors."""
    boxes, scores, levels, cutoff = args
    n = len(scores)
    assert all(x.is_contiguous() for x in (boxes,scores,levels))
    assert cutoff == .7
    g = torch.Generator(device="cpu").manual_seed(generator_seed(slot))
    device = levels.device
    xy = torch.cat((torch.rand(n,2,generator=g),torch.rand(n,2,generator=g)+10),1)
    s = torch.rand(n,generator=g)
    labels = torch.randint(0,80,(n,),generator=g)
    order = torch.randperm(n,generator=g)
    coordinates = {"actual":boxes,"public":xy.to(device)}
    confidence = {"actual":scores,"random":s.to(device)}
    groups = {"actual":levels,"shuffled":levels[order.to(device)],"five":(labels//16).to(device),
              "ten":(labels//8).to(device),"eighty":labels.to(device)}
    return {p:(coordinates[b], confidence[c], groups[l], cutoff)
            for p,(b,c,l) in settings(HIGH).items() if p!="roi"}


def measure(run, image, cap, net, x, tables, smoke):
    net.rpn._pre_nms_top_n["testing"] = cap
    assert get(MODEL,net) == (THRESHOLD,cap)
    fn = partial(net,[x])
    reference, source = forward_with_trace(fn,[STOCK]*len(SITES))
    fields = {k:list(v.shape) for k,v in reference.items()}
    assert set(fields)=={"labels","scores","boxes"}
    assert all(torch.isfinite(y).all().item() for y in reference.values())
    run.write("input", params=dict(threshold=THRESHOLD, cap=cap), image=image, shape=list(x.shape),
              tensor=fingerprint(x.cpu().numpy()),output=fields,hw=telemetry())
    funcs = table(tables,[k for k in LOCAL_ARMS if k!="stock"])
    funcs["stock"] = STOCK
    # Construct the factual and altered bank once and interleave them in random order.
    # No altered inputs enter the complete forwards.
    bank = {site: args for site,(args,_) in zip(SITES,source,strict=True)}
    keeps = {site: keep for site,(_,keep) in zip(SITES,source,strict=True)}
    if cap==HIGH:
        bank.update(interventions(source[0][0],image["slot"]))
        assert all(a is b for a,b in zip(bank["rpn"][:3],source[0][0][:3],strict=True))
    assert set(bank)==set(settings(cap))
    for p in run.order(bank):
        args = bank[p]
        keep = keeps[p] if p in keeps else STOCK(*args)
        local(run,p,args,keep,tables,funcs,smoke)
    del args, keep, bank, keeps
    plans = {k:tuple(funcs[t] for t in v) for k,v in FULL_ARMS.items()}
    full(run,fn,plans,reference,source,smoke)
    assert box_ops.batched_nms is STOCK
    run.write("end_input",hw=telemetry())


def main(args):
    out = args.out or RESULTS/"nms_cap"
    if args.smoke and out.resolve() == (RESULTS/"nms_cap").resolve():
        raise ValueError("Choose a separate --out for preflight")
    r = args.run
    tables, builds = libraries()
    net, transform = initialize(MODEL)
    assert not net.training and get(MODEL,net)==(THRESHOLD,LOW)
    jobs = requests(r,args.smoke)
    with torch.inference_mode(), session(out/f"{MODEL}-{r}.jsonl.gz",seed(r),
                                        [HERE/k for k in CODE]) as run:
        run.tags = dict(model=MODEL,run=r,smoke=args.smoke)
        net.cuda()
        run.write("libs",builds=builds,torchvision=torchvision.__version__)
        for j,(image,cap) in enumerate(jobs):
            run.tags.update(slot=int(image["slot"]),cap=cap)
            measure(run,image,cap,net,tensor(image,transform).cuda(),tables,args.smoke)
            print(MODEL,r,j+1,"/",len(jobs),image["image_id"],cap,flush=True)
        del run.tags["slot"], run.tags["cap"]
        print("Complete",MODEL,r,len(jobs),flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=int,choices=range(3),required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args())
