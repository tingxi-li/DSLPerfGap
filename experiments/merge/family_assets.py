"""K2c. Reconstruct pretrained instances and compare registration with the census."""
from argparse import ArgumentParser
from functools import lru_cache
from importlib import import_module
from math import prod
import subprocess

from experiments.pilot.assets import digest
from .build import HERE
from .design import read
from .family_frame import selected
from .flat_catalog import VERSION,shape
from .flat_catalog_report import offsets
from .models import directory
from .stats import write_csv

WEIGHTS=HERE/"family_weights.csv"
DETAIL=HERE/"family_params.csv"
SITES=HERE/"family_sites.csv"


@lru_cache(maxsize=None)
def resources(model):
    chosen=selected()[model]
    rows=[x for x in read(WEIGHTS) if x["model"]==model]
    if chosen["hub"]:
        assert [q["file"] for q in rows]==["config.json","model.safetensors"]
        assert len({x["revision"] for x in rows})==1
        for q in rows:
            assert q["url"]=="https://huggingface.co/"+chosen["hub"]+"/resolve/"+q["revision"]+"/"+q["file"]
            assert len(q["revision"])==40 and len(q["sha256"])==64
    else:
        r,=rows
        assert r["url"]==chosen["url"] and r["url"].endswith("/"+r["file"])
        assert r["sha256"].startswith(r["file"].split("-")[-1].split(".")[0])
    return rows


@lru_cache(maxsize=None)
def info(model):
    row,=[v for v in read(DETAIL) if v["model"]==model]
    return row


@lru_cache(maxsize=None)
def sites(model):
    return {r["name"]:r for r in read(SITES) if r["model"]==model}


def verify(model,fetch=False):
    dest=directory(model)
    files=[]
    for v in resources(model):
        path=dest/v["file"]
        if fetch and not path.exists():
            dest.mkdir(exist_ok=True,parents=True)
            tmp=path.with_suffix(".part")
            subprocess.run(["curl","-fsSL","--retry","4","--connect-timeout","20",v["url"],"-o",tmp],
                           check=True)
            assert tmp.stat().st_size==int(v["size"]) and digest(tmp)==v["sha256"]
            tmp.replace(path)
        assert path.stat().st_size==int(v["size"]) and digest(path)==v["sha256"]
        files.append(path)
    return files[-1]


def network(model,fetch=False):
    import timm
    import torch
    from safetensors.torch import load_file
    assert timm.__version__==VERSION
    row=selected()[model]
    path=verify(model,fetch)
    net=timm.create_model(row["checkpoint"],pretrained=False)
    assert net.num_classes==1000
    if path.suffix==".safetensors":
        state=load_file(str(path))
    else:
        assert row["arch"] in ("gcvit_base","gcvit_xxtiny")
        state=torch.load(path,map_location="cpu",weights_only=True)
    module=import_module(type(net).__module__)
    filt=getattr(module,"checkpoint_filter_fn",None)
    if filt:
        state=filt(state,net)
    net.load_state_dict(state,strict=True)
    return net.requires_grad_(False).eval()


def metadata(model,net):
    x=shape(net)
    assert x["family"]==selected()[model]["family"]
    assert x["dtypes"]==["torch.float32"] and not x["tied"] and not x["noncontiguous"]
    module=dict(net.named_modules())
    seq,n=offsets(x["params"])
    calls=[]
    for name,w,b,dims in x["sites"]:
        if prod(dims)%4 or not 0<prod(dims)<=2**24:
            continue
        assert len(dims)==1 and w==name+".weight" and b==name+".bias"
        hit=int(bool(seq[w]%4 or seq[b]%4))
        calls.append(dict(model=model,name=name,ordinal=len(calls),width=dims[0],eps=module[name].eps,
                          gamma=seq[w],beta=seq[b],exposed=hit))
    d=dict(model=model,parameters=n,arrays=len(seq),registered=len(calls),exposed=sum(q["exposed"] for q in calls))
    return d,calls


def main(args):
    import torch
    torch.set_num_threads(1)
    details=[]
    all_calls=[]
    for model in selected():
        net=network(model,not args.check)
        d,v=metadata(model,net)
        print(model,d["parameters"],d["registered"],d["exposed"],flush=True)
        details.append(d)
        all_calls.extend(v)
        del net
    for p,rows in ((DETAIL,details),(SITES,all_calls)):
        if args.record:
            write_csv(p,rows)
        assert read(p)==[{k:str(v) for k,v in x.items()} for x in rows]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    p.add_argument("--check",action="store_true")
    main(p.parse_args())
