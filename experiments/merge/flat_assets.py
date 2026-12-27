"""K2b. Pretrained images and the actual parameter order of six timm classifiers."""
from argparse import ArgumentParser
import json
from random import Random
import subprocess

from experiments.pilot.assets import digest
from .build import HERE
from .design import read
from .flat_catalog import shape,VERSION
from .models import directory
from .stats import write_csv

RESOURCES=HERE/"flat_resources.csv"
SITES=HERE/"flat_sites.csv"
NETS=HERE/"flat_models.csv"
MODELS=("swint","swins","swin","swin2t","maxvit","convnext")
PIXELS={key:(256 if key=="swin2t" else 224) for key in MODELS}
REPS=7
BATCHES=(1,16)
START=3500


def resources(key):
    rows=[q for q in read(RESOURCES) if q["id"]==key]
    assert [q["file"] for q in rows]==["config.json","model.safetensors"]
    assert rows[0]["repo"]==rows[1]["repo"] and rows[0]["revision"]==rows[1]["revision"]
    return rows


def verify(key,fetch=False):
    d=directory(key)
    for z in resources(key):
        dest=d/z["file"]
        if not dest.exists() and fetch:
            d.mkdir(parents=True,exist_ok=True)
            part=dest.with_suffix(".part")
            url="https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**z)
            subprocess.run(["curl","-fsSL","--retry","4","--connect-timeout","20",url,"-o",part],check=True)
            assert part.stat().st_size==int(z["size"]) and digest(part)==z["sha256"]
            part.replace(dest)
        assert dest.stat().st_size==int(z["size"]) and digest(dest)==z["sha256"]
    return resources(key)


def network(key,fetch=False):
    import timm
    from safetensors.torch import load_file
    assert timm.__version__==VERSION
    rows=verify(key,fetch)
    name=rows[0]["repo"].split("/")[1]
    model=timm.create_model(name,pretrained=False)
    weights=load_file(str(directory(key)/"model.safetensors"))
    if key in ("swint","swins","swin"):
        from timm.models.swin_transformer import checkpoint_filter_fn
    elif key=="swin2t":
        from timm.models.swin_transformer_v2 import checkpoint_filter_fn
    elif key=="maxvit":
        from timm.models.maxxvit import checkpoint_filter_fn
    else:
        checkpoint_filter_fn=None
    if checkpoint_filter_fn:
        weights=checkpoint_filter_fn(weights,model)
    model.load_state_dict(weights,strict=True)
    return model.requires_grad_(False).eval()


def indices(run,batch):
    assert run in range(3) and batch in BATCHES
    frame=list(range(3925))
    Random(41129).shuffle(frame)
    return [frame[j:j+batch] for j in (START+max(BATCHES)*(run*REPS+p) for p in range(REPS))]


def details(key,net):
    z=shape(net)
    assert z["dtypes"]==["torch.float32"] and z["noncontiguous"]==0 and not z["tied"]
    starts={}
    pos=0
    transitions=[]
    for name,n in z["params"]:
        starts[name]=pos
        if n%4:
            transitions.append((name,n,pos%4,(pos+n)%4))
        pos+=n
    layers=dict(net.named_modules())
    sites=[]
    for i,(label,w,b,dims) in enumerate(z["sites"]):
        width,=dims
        assert width%4==0 and w==label+".weight" and b==label+".bias"
        m=layers[label]
        sites.append(dict(model=key,ordinal=i,name=label,width=width,eps=m.eps,
                          gamma=starts[w],beta=starts[b],wmod=starts[w]%4,bmod=starts[b]%4,
                          exposed=int(bool(starts[w]%4 or starts[b]%4))))
    r=resources(key)[0]
    model=dict(model=key,repo=r["repo"],revision=r["revision"],family=z["family"],
               pixels=PIXELS[key],parameters=pos,arrays=len(starts),sites=len(sites),
               exposed=sum(x["exposed"] for x in sites),transitions=json.dumps(transitions))
    return model,sites


def main(args):
    nets=[]
    info=[]
    for key in MODELS:
        model=network(key,args.fetch)
        net,sites=details(key,model)
        print(key,net["sites"],net["exposed"],net["parameters"],flush=True)
        nets.append(net)
        info.extend(sites)
        del model
    for f,rows in ((SITES,info),(NETS,nets)):
        if args.record:
            write_csv(f,rows)
        assert read(f)==[{k:str(v) for k,v in x.items()} for x in rows]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    p.add_argument("--check",dest="fetch",action="store_false")
    main(p.parse_args())
