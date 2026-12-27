"""Revisit the BF16 precision criterion with matched values and actual Git code."""
import argparse
import gc
from pathlib import Path

import torch

from experiments.pilot.common import compare, load_py, session
from experiments.pilot.paged import TOTALS, QUERIES, WHERE, subset
from experiments.pilot.assets import digest
from .build import HERE, RESULTS
from .kv_git import Git,views
from .kv_history import compare_mixed,slots,check_writes,scope,FILES as ORIGINAL


def common_inputs(case):
    matched,result=dict(case),dict(case)
    counts={}
    for k,t in case.items():
        if not torch.is_tensor(t) or t.dtype!=torch.bfloat16:
            continue
        if k.startswith("output_"):
            result[k]=torch.empty_like(t,dtype=torch.float16)
        else:
            converted=t.half()
            aligned=converted.bfloat16()
            assert torch.isfinite(converted).all() and torch.equal(aligned.half(),converted), k
            gap=(aligned.float()-t.float()).abs()
            counts[k]=dict(elements=t.numel(),changed=int(torch.count_nonzero(gap)),maximum=float(gap.max()))
            # Loss of BF16 significand bits only at the bottom of the FP16 range.
            assert counts[k]["maximum"]<=2**-25 and not torch.any((gap>0)&(t.abs()>=2**-17))
            matched[k],result[k]=aligned,converted
    return matched,result,counts


def dense64(case,totals,qs):
    """Read the page table in logical order and use explicit positions in the causal mask."""
    pieces=[]
    device=case["query"].device
    offset=0
    for i,(n,m) in enumerate(zip(totals,qs,strict=True)):
        query=case["query"][offset:offset+m].double().transpose(0,1)
        offset+=m
        pos=torch.arange(n,device=device)
        within=case["value_cache"].size(1)
        pages=case["block_tables"][i].index_select(0,pos//within).long()
        def gather(name):
            x=case[name][pages,pos%within].double().transpose(0,1)
            return x.repeat_interleave(len(query)//len(x),dim=0)
        key,value=gather("key_cache"),gather("value_cache")
        z=torch.bmm(query,key.transpose(1,2))*case["softmax_scale"]
        z.masked_fill_(pos[None,:]>pos[-m:,None],float("-inf"))
        pieces.append(torch.bmm(z.softmax(-1),value).transpose(0,1))
    assert offset==len(case["query"])
    return torch.cat(pieces)


def rel64(a,b):
    gap=torch.linalg.vector_norm(a.double()-b.double())
    return float(gap/torch.linalg.vector_norm(b.double()).clamp_min(1e-30))


def validate(run,git,x,ref,exact,totals,qs,label):
    call=x.copy()
    backing=views(git,call,init=True)
    slot=slots(call,totals,qs)
    check_writes(git,call,slot)
    y,z=[git.combined(call,backing,slot,arm).clone() for arm in ("old","new")]
    rounded=exact.to(y.dtype)
    assert y.dtype==z.dtype==call["query"].dtype
    run.write(label,dtype=str(y.dtype),to_fp32=rel64(ref,exact),
              rounded=rel64(rounded,exact),old_to_double=rel64(y,exact),new_to_double=rel64(z,exact),
              old_to_rounded=rel64(y,rounded),new_to_rounded=rel64(z,rounded),pair=rel64(z,y),
              old=compare(y.float(),ref), new=compare(z.float(),ref))


@torch.inference_mode()
def main(args):
    seed=781200+args.run*200+len(scope.MODELS)
    files=ORIGINAL+scope.CODE+[str(HERE/name) for name in ("cache_dtype.py","CACHE_DTYPE.md","kv_history.py","PRECISION.md")]
    path=args.out/f"mixed-{args.run}.jsonl.gz"
    with session(path,seed,files) as run:
        git=Git()
        infra=load_py("precise_16828",WHERE/"infra.py")
        run.tags=dict(pr=16828,run=args.run)
        run.write("configuration",hashes=git.hashes,infra=digest(WHERE/"infra.py"),smoke=args.smoke)
        for totals in run.order(TOTALS[:1] if args.smoke else TOTALS):
            torch.manual_seed(seed+TOTALS.index(totals))
            w=infra.Workload("cross",seq_lens=list(zip(QUERIES[-1],totals,strict=True)),
                             num_query_heads=16,num_kv_heads=2,head_size=128,block_size=32,
                             num_blocks=2048,dtype="bfloat16")
            full=infra.generate_inputs(w)
            matched,changed,counts=common_inputs(full)
            run.write("projection",draw=TOTALS.index(totals),counts=counts)
            requested=[(h,q) for h in (8,16) for q in QUERIES]
            for heads,qs in run.order([requested[0],requested[-1]] if args.smoke else requested):
                run.tags.update(totals=totals,heads=heads,lengths=qs)
                x,gold=subset(full,qs,totals,heads)
                z,common=subset(matched,qs,totals,heads)
                y,ref=subset(changed,qs,totals,heads)
                assert torch.equal(common,ref)
                original=dense64(x,totals,qs)
                exact=dense64(z,totals,qs)
                run.write("reference_shift",relative=rel64(exact,original),
                          maximum=float((exact-original).abs().max()))
                validate(run,git,x,gold,original,totals,qs,"accuracy")
                validate(run,git,z,common,exact,totals,qs,"common")
                validate(run,git,y,ref,exact,totals,qs,"accuracy")
                compare_mixed(run,git,y,ref,totals,qs)
                del x,y,z,common,ref,gold,exact,original
            del changed,full,matched
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=RESULTS/"cache_dtype")
    main(p.parse_args())
