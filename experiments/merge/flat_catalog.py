"""K2a. CPU structural census of registered affine LayerNorm parameters."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
from random import Random
import resource
import warnings

from .build import CACHE,HERE,RESULTS
from .design import read
from .stats import write_csv

INDEX=HERE/"flat_architectures.csv"
CATALOG="flat_catalog.jsonl"
FOLDER=CACHE/"flat_catalog"
VERSION="1.0.20"
PREVIEW=("swin_tiny_patch4_window7_224","swin_small_patch4_window7_224","swin_base_patch4_window7_224",
         "convnext_base","vit_tiny_patch16_224","deit_small_patch16_224","maxvit_tiny_tf_224",
         "swinv2_tiny_window8_256")
SEED=9431151


def registry():
    import timm
    assert timm.__version__==VERSION
    groups=defaultdict(list)
    for tag in timm.list_models(pretrained=True):
        groups[tag.split(".")[0]].append(tag)
    for i,(arch,tags) in enumerate(sorted(groups.items())):
        yield dict(index=i,arch=arch,tags=len(tags),prelim=int(arch in PREVIEW))


def shape(net):
    import torch
    params=[]
    dtypes=set()
    duplicate=[]
    current=set()
    for key,x in net.named_parameters(remove_duplicate=False):
        if id(x) in current:
            duplicate.append(key)
        current.add(id(x))
    bad_stride=0
    for key,x in net.named_parameters():
        assert x.device.type=="cpu"
        params.append((key,x.numel()))
        dtypes.add(str(x.dtype))
        bad_stride+=int(not x.is_contiguous())
    sites=[]
    subclasses=Counter()
    mapping={id(x):k for k,x in net.named_parameters()}
    for key,m in net.named_modules():
        if not isinstance(m,torch.nn.LayerNorm):
            continue
        if type(m).__name__!="LayerNorm" or m.weight is None or m.bias is None:
            subclasses[type(m).__name__]+=1
            continue
        assert tuple(m.weight.shape)==tuple(m.bias.shape)==tuple(m.normalized_shape)
        sites.append((key,mapping[id(m.weight)],mapping[id(m.bias)],list(m.normalized_shape)))
    return dict(family=type(net).__module__+"."+type(net).__name__,params=params,
                dtypes=sorted(dtypes),noncontiguous=bad_stride,tied=duplicate,
                skipped=dict(subclasses),sites=sites)


def inspect(item):
    import gc
    import timm
    import torch
    i=int(item["index"])
    torch.set_num_threads(1)
    torch.manual_seed(SEED+i)
    payload=dict(index=i,arch=item["arch"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model=timm.create_model(item["arch"],pretrained=False)
            payload.update(ok=True,**shape(model))
            del model
    except Exception as exc:
        payload.update(ok=False,failure=type(exc).__name__,detail=str(exc).splitlines()[0][:200] if str(exc) else "")
    gc.collect()
    return payload


def limit():
    # This concerns CPU model construction only.
    cap=32*2**30
    _,hard=resource.getrlimit(resource.RLIMIT_AS)
    if hard!=resource.RLIM_INFINITY:
        cap=min(cap,hard)
    resource.setrlimit(resource.RLIMIT_AS,(cap,hard))


def stamp():
    return sha256(Path(__file__).read_bytes()+INDEX.read_bytes()).hexdigest()


def main(args):
    import timm
    import torch
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(1)
    rows=list(registry())
    if args.record:
        write_csv(INDEX,rows)
        print("Indexed",len(rows),sum(q["tags"] for q in rows))
        return
    assert read(INDEX)==[{k:str(v) for k,v in x.items()} for x in rows]
    raw=RESULTS/CATALOG
    assert not raw.exists()
    mark=stamp()
    cache=FOLDER/mark
    cache.mkdir(exist_ok=True,parents=True)
    pending=[q for q in rows if not (cache/f'{q["index"]}.json').exists()]
    Random(SEED).shuffle(pending)
    context=multiprocessing.get_context("forkserver")
    with context.Pool(args.workers,initializer=limit,maxtasksperchild=16) as pool:
        for i,x in enumerate(pool.imap_unordered(inspect,pending)):
            file=cache/f'{x["index"]}.json'
            tmp=file.with_suffix(".tmp")
            tmp.write_text(json.dumps(x,separators=(",",":"),allow_nan=False))
            tmp.replace(file)
            if i%10==0 or not x["ok"]:
                print(i+1,len(pending),x["arch"],x["ok"],x.get("failure",""),flush=True)
    raw.parent.mkdir(exist_ok=True,parents=True)
    with raw.with_suffix(".temp").open("w") as stream:
        print(json.dumps(dict(timm=timm.__version__,torch=str(torch.__version__),stamp=mark)),file=stream)
        for x in rows:
            print((cache/f'{x["index"]}.json').read_text(),file=stream)
    raw.with_suffix(".temp").replace(raw)
    print("Finished",len(rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    main(p.parse_args())
