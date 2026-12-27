"""Public requests for BERT, T5, SSD-MobileNet and the two YOLO architectures."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from random import Random
from zipfile import ZipFile

import numpy as np

from .build import HERE
from .design import read
from .stats import write_csv
from .zoo_assets import ZOO,EXTRA,digest
from experiments.pilot.assets import DATA,HASHES

REQUESTS=HERE/"zoo_requests.csv"
REPS=7
RUNS=3
ENCODER=2048
MAX_LENGTH=2048
TOTAL=REPS*RUNS
CAPACITY=dict(bert=32,t5=4,vision=4)


def h(s):
    return sha256(s).hexdigest()


def fingerprint(a):
    return h(f"{a.dtype} {a.shape} ".encode()+np.ascontiguousarray(a).tobytes())


def file(name):
    p=ZOO/name
    assert digest(p)==EXTRA[name][1]
    return p


@lru_cache(maxsize=None)
def texts(name):
    from tokenizers import Tokenizer
    enc=Tokenizer.from_file(str(file(name+".json")))
    enc.no_truncation()
    enc.no_padding()
    n=CAPACITY[name]*TOTAL
    encode=lambda s:enc.encode(s,add_special_tokens=False).ids
    results=[]
    fingerprints=set()
    if name=="t5":
        p=DATA/"LongBench/data.zip"
        assert digest(p)==HASHES["data.zip"]
        with ZipFile(p) as z:
            rows=sorted(map(json.loads,z.open("data/multifieldqa_en.jsonl")),key=lambda v:v["_id"])
        seen=set()
        for row in rows:
            doc=row["context"]
            code=h(doc.encode())
            if code in seen:
                continue
            seen.add(code)
            ids=encode(doc)
            if len(ids)<ENCODER+MAX_LENGTH-2:
                continue
            prefix=ids[:ENCODER-1]+[1]
            continuation=[0]+ids[ENCODER-1:ENCODER+MAX_LENGTH-2]
            value=np.array(prefix+continuation,np.int64)
            k=fingerprint(value[:31])
            if k in fingerprints:
                continue
            fingerprints.add(k)
            results.append((row["_id"],code,value))
            if len(results)==n:
                break
    else:
        assert name=="bert"
        groups=[p for a in json.load(file("dev-v1.1.json").open())["data"] for p in a["paragraphs"]]
        seen=set()
        for g in sorted(groups,key=lambda p:p["qas"][0]["id"]):
            q=g["qas"][0]
            a=encode(q["question"])[:64]
            text=g["context"]
            code=h(text.encode())
            if code in seen:
                continue
            seen.add(code)
            b=encode(text)[:253-len(a)]
            seq=[101]+a+[102]+b+[102]
            mask=[1]*len(seq)
            seg=[0]*(len(a)+2)+[1]*(len(b)+1)
            pad=[0]*(256-len(seq))
            value=np.array([seq+pad,mask+pad,seg+pad],np.int64)
            k=fingerprint(value)
            if k in fingerprints:
                continue
            fingerprints.add(k)
            results.append((q["id"],code,value))
            if len(results)==n:
                break
    assert len(results)==n,(name,len(results),n)
    assert len({fingerprint(r[-1]) for r in results})==n
    return results


@lru_cache(maxsize=1)
def images():
    from experiments.pilot.vision_assets import IMAGES,CORPUS_HASH
    import pyarrow.parquet as pq
    assert digest(IMAGES)==CORPUS_HASH
    data=pq.read_table(IMAGES,columns=["image"]).column("image")
    assert len(data)==3925
    ids=list(range(len(data)))
    Random(41129).shuffle(ids)
    return [(str(i),h(v),v) for i in ids[3200:3200+TOTAL*CAPACITY["vision"]]
            for v in (data[i].as_py()["bytes"],)]


def source(name):
    return images() if name=="vision" else texts(name)


def rows():
    for group,width in CAPACITY.items():
        records=source(group)
        assert len(records)==width*TOTAL
        for i,(key,code,x) in enumerate(records):
            yield dict(group=group,run=i//width%RUNS,request=i//width//RUNS,position=i%width,key=key,
                       content=code,data=code if group=="vision" else fingerprint(x))


def requests():
    items=read(REQUESTS)
    for g,width in CAPACITY.items():
        values=[x for x in items if x["group"]==g]
        assert len(values)==width*TOTAL
        for col in ("key","content","data"):
            assert len({z[col] for z in values})==len(values)
        for i,x in enumerate(values):
            assert int(x["run"])==i//width%RUNS and int(x["request"])==i//width//RUNS
            assert int(x["position"])==i%width and len(x["data"])==len(x["content"])==64
    return items


def family(i):
    return "bert" if i<4 else "t5" if i==10 else "vision"


def identity(i,run,j,batch):
    group=family(i)
    linked=[x for x in requests() if x["group"]==group and int(x["run"])==run and
            int(x["request"])==j and int(x["position"])<batch]
    assert len(linked)==batch
    return linked


def samples(i,run,j,batch):
    name=family(i)
    pool={k:(code,v) for k,code,v in source(name)}
    for record in identity(i,run,j,batch):
        code,x=pool[record["key"]]
        assert record["content"]==code
        assert record["data"]==(code if name=="vision" else fingerprint(x))
        yield x


def feed(i,run,j,batch,size):
    values=list(samples(i,run,j,batch))
    if i<=3:
        assert size==256
        x=np.stack(values)
        return {"unique_ids_raw_output___9:0":np.arange(batch,dtype=np.int64)+1000000+j*batch,
                **{k+":0":np.ascontiguousarray(x[:,u,:]) for u,k in
                   enumerate(("input_ids","input_mask","segment_ids"))}}
    if i==10:
        assert 32<=size<=MAX_LENGTH
        x=np.stack(values)
        # Explicitly separated encoder and supplied decoder prefix.
        return {"input_ids":np.ascontiguousarray(x[:,ENCODER:ENCODER+size]),
                "encoder_ids":np.ascontiguousarray(x[:,ENCODER-size:ENCODER])}
    from PIL import Image
    rgb=[Image.open(BytesIO(v)).convert("RGB") for v in values]
    if i<165:
        assert size==300
        return {("image_tensor:0" if i==157 else "inputs"):np.stack([
            np.asarray(im.resize((size,size),Image.Resampling.BILINEAR),np.uint8) for im in rgb])}
    assert batch==1 and size%32==0
    im,=rgb
    w,h=im.size
    k=min(size/w,size/h)
    a,b=int(w*k),int(h*k)
    boxed=Image.new("RGB",(size,size),(128,128,128))
    boxed.paste(im.resize((a,b),Image.Resampling.BICUBIC),((size-a)//2,(size-b)//2))
    x=np.asarray(boxed,dtype=np.float32)/255
    return dict(input_1=np.ascontiguousarray(x.transpose(2,0,1)[None]),
                image_shape=np.array([[h,w]],dtype=np.float32))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    if p.parse_args().record:
        write_csv(REQUESTS,list(rows()))
    assert requests()==[{k:str(v) for k,v in r.items()} for r in rows()]
    print("Public inputs",len(requests()))
