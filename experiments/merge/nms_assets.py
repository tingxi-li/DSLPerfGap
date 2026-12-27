"""Pinned detection weights and a model-independent sample of annotated COCO validation images."""
import argparse
import hashlib
from pathlib import Path
import subprocess

from .build import HERE
from .design import read
from .native_build import GIT
from .stats import write_csv

BASE = GIT/"vision-assets"
HF = "cf0b22332314a937e9dc8a1957b21725430bb41d"
SHARDS = (
    ("val-00000-of-00002-c4f2e391ee4aba11.parquet",
     "dc7a465827eab75e825eb38c9993e6b04fcf918fc2f034504d5760aedfa71d7c"),
    ("val-00001-of-00002-7af5414a3b178949.parquet",
     "fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859"))
MODELS = {
    "faster": ("fasterrcnn_resnet50_fpn_v2","FasterRCNN_ResNet50_FPN_V2_Weights"),
    "mobile": ("fasterrcnn_mobilenet_v3_large_320_fpn","FasterRCNN_MobileNet_V3_Large_320_FPN_Weights"),
    "mask": ("maskrcnn_resnet50_fpn_v2","MaskRCNN_ResNet50_FPN_V2_Weights"),
    "retina": ("retinanet_resnet50_fpn_v2","RetinaNet_ResNet50_FPN_V2_Weights"),
    "fcos": ("fcos_resnet50_fpn","FCOS_ResNet50_FPN_Weights"),
    "ssd": ("ssd300_vgg16","SSD300_VGG16_Weights"),
    "lite": ("ssdlite320_mobilenet_v3_large","SSDLite320_MobileNet_V3_Large_Weights"),
}
TWO_STAGE = ("faster","mobile","mask")
AVAILABLE = 39


def sha(path):
    with open(path,"rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def get(url, path, key):
    assert url.startswith(("https://download.pytorch.org/models/", "https://huggingface.co/datasets/detection-datasets/coco/"))
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix+".part")
        subprocess.run(["curl","--connect-timeout","15","--max-time","600","--retry","3",
                        "-fsSL",url,"-o",str(tmp)],check=True)
        assert sha(tmp).startswith(key),path
        tmp.replace(path)
    result = sha(path)
    assert result.startswith(key)
    return result


def checkpoint(name):
    import torchvision
    from torchvision.models import detection
    assert torchvision.__version__.startswith("0.23.0")
    model, entry = MODELS[name]
    return getattr(detection,model), getattr(detection,entry).COCO_V1


def obtain():
    for name, key in SHARDS:
        url=f"https://huggingface.co/datasets/detection-datasets/coco/resolve/{HF}/data/{name}"
        path=BASE/name
        yield dict(kind="images",source=name,url=url,sha256=get(url,path,key),bytes=path.stat().st_size)
    for name in MODELS:
        _, w = checkpoint(name)
        file = w.url.rsplit("/",1)[-1]
        key = file.rsplit("-",1)[1].split(".")[0]
        assert len(key) == 8
        path = BASE/"checkpoints"/file
        digest=get(w.url,path,key)
        print("Checked",file,path.stat().st_size,digest,flush=True)
        yield dict(kind="weights",source=name,url=w.url,sha256=digest,bytes=path.stat().st_size)


def priority(number):
    return hashlib.sha256(f"merge-vision-01:{number}".encode()).hexdigest()


def sample():
    import pyarrow.parquet as pq
    from PIL import Image
    coords = {}
    for name,_ in SHARDS:
        table = pq.read_table(BASE/name, columns=["image_id","height","width"])
        for j,v in enumerate(table.to_pylist()):
            key = int(v["image_id"])
            assert key not in coords
            coords[key]=(name,j,v["height"],v["width"])
    assert len(coords)==4952
    selected=sorted(coords, key=priority)[:AVAILABLE]
    root=BASE/"images"
    root.mkdir(exist_ok=True)
    for name,_ in SHARDS:
        pos={coords[k][1]:k for k in selected if coords[k][0]==name}
        j=0
        for chunk in pq.ParquetFile(BASE/name).iter_batches(batch_size=32,columns=["image"]):
            for obj in chunk.column(0):
                if j in pos:
                    content=obj.as_py()["bytes"]
                    (root/f"{pos[j]}.jpg").write_bytes(content)
                j+=1
    for k,number in enumerate(selected):
        name,j,h,w=coords[number]
        file=root/f"{number}.jpg"
        with Image.open(file) as im:
            assert im.size==(w,h)
            im.verify()
        yield dict(slot=k,run=k%3,request=k//3-1,role="preflight" if k<3 else "measurement",
                   image_id=number,priority=priority(number),height=h,width=w,source=name,row=j,
                   file=file.name,sha256=sha(file))


def verify():
    assets=read(HERE/"nms_assets.csv")
    images=read(HERE/"nms_images.csv")
    assert [r["source"] for r in assets]==[s[0] for s in SHARDS]+list(MODELS)
    assert [r["sha256"] for r in assets[:2]]==[s[1] for s in SHARDS]
    assert len(images)==len({v["image_id"] for v in images})==len({v["sha256"] for v in images})==AVAILABLE
    assert [t["priority"] for t in images]==sorted(priority(t["image_id"]) for t in images)
    for k,v in enumerate(images):
        assert (int(v["slot"]),int(v["run"]),int(v["request"]))==(k,k%3,k//3-1)
        assert (k<3)==(v["role"]=="preflight")
        assert priority(v["image_id"])==v["priority"]
    return assets,images


def initialize(name):
    import torch
    torch.hub.set_dir(str(BASE))
    ckpt,weights=checkpoint(name)
    r,=[t for t in verify()[0] if t["source"]==name]
    assert weights.url==r["url"]
    assert sha(BASE/"checkpoints"/weights.url.rsplit("/",1)[-1])==r["sha256"]
    net=ckpt(weights=weights,progress=False).eval()
    return net,weights.transforms()


def tensor(v, transform):
    from PIL import Image
    file=BASE/"images"/v["file"]
    assert sha(file)==v["sha256"]
    with Image.open(file) as h:
        x=transform(h.convert("RGB"))
    assert tuple(x.shape)==(3,int(v["height"]),int(v["width"]))
    return x


def ensure(write=False):
    for stem, entries in (("assets",list(obtain())),("images",list(sample()))):
        path=HERE/f"nms_{stem}.csv"
        if write:
            write_csv(path,entries)
        assert read(path)==[{k:str(v) for k,v in r.items()} for r in entries]
    verify()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true",help="Initialize the input manifests")
    parser.add_argument("--test",action="store_true",help="Construct each checkpoint on CPU")
    args=parser.parse_args()
    ensure(args.write)
    if args.test:
        for name in MODELS:
            net,transform=initialize(name)
            v=verify()[1][0]
            print(name,tuple(tensor(v,transform).shape),net.transform.min_size,
                  getattr(net,"score_thresh",getattr(getattr(net,"roi_heads",None),"score_thresh",None)),flush=True)
            del net
