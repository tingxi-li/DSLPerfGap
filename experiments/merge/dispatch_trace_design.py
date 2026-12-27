"""R. Work with complete recorded sequences for the first prompt of each existing group."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from random import Random

import numpy as np

from .build import HERE
from .design import read
from .stats import write_csv
from .trace_assets import FAMILIES,paths,verify
from .trace_design import SELECTED,SHAPES,priority

INDEX=HERE/"dispatch_trace_grid.csv"
PR=4529
ARMS=("old","aa","new","no_sort","narrow","both")
PHASES=("prefill","decode")
SWEEPS=5
BLOCKS=31


def seed(k,r):
    return 4529000+FAMILIES.index(k)*100+r


def choices(k,r):
    group=[z for z in read(HERE/SELECTED) if int(z["run"])==r and z["slot"]=="0"]
    assert [int(x["request"]) for x in group]==list(range(6))
    return group


def array(k,r):
    meta,archive=paths(k)
    verify(k)
    header=json.loads(meta.read_text())
    e,h,_,_,_,layers=SHAPES[k]
    assert len(header["moe_layers"])==layers
    requests={str(t["req"]):t for t in header["requests"]}
    with np.load(archive,allow_pickle=False) as data:
        for j,t in enumerate(choices(k,r)):
            original=requests[t[k]]
            assert priority(original["prompt_id"])==t["digest"]
            rows={}
            seq={}
            for ph in PHASES:
                a=data[f'ids_{t[k]}_{ph}']
                assert a.dtype==np.uint16 and a.shape[1:]==(layers,h) and a.max()<e
                assert (np.diff(np.sort(a.astype(np.int32),axis=-1),axis=-1)>0).all()
                assert len(a)>=(1 if ph=="decode" else 8)
                rows[ph]=len(a)
                rows[ph+"_hash"]=sha256(a.tobytes()).hexdigest()
                seq[ph]=a.astype("<i8")
            assert rows["prefill"]+rows["decode"]==original["routed_rows"]
            yield dict(model=k,run=r,request=j,record=int(t[k]),prompt=t["digest"],domain=t["domain"],
                       split=t["split"],experts=e,top=h,layers=layers,**rows),seq


def design(k,r):
    table=[]
    fields=("model","prompt","domain","split","prefill_hash","decode_hash")
    for raw in read(INDEX):
        if raw["model"]==k and int(raw["run"])==r:
            table.append({f:(v if f in fields else int(v)) for f,v in raw.items()})
    assert len(table)==6
    e,h,_,_,_,layers=SHAPES[k]
    for j,(q,t) in enumerate(zip(table,choices(k,r),strict=True)):
        assert (q["request"],q["record"],q["prompt"])==(j,int(t[k]),t["digest"])
        assert (q["domain"],q["split"])==(t["domain"],t["split"])
        assert (q["experts"],q["top"],q["layers"])==(e,h,layers)
        assert q["decode"]>0 and q["prefill"]>=8
        assert all(len(q[ph+"_hash"])==64 for ph in PHASES)
    return table


def order(k,r):
    indexes=list(range(6))
    Random(seed(k,r)+332).shuffle(indexes)
    return indexes


def count(q,phase):
    return 1 if phase=="prefill" else q["decode"]


def tokens(q,phase):
    return q["prefill"] if phase=="prefill" else 1


def source_width(q,phase,arm):
    e=q["experts"]
    if arm in ("narrow","both"):
        e=min(e,max(32,tokens(q,phase)*q["top"]))
    return 1<<(min(e,256)-1).bit_length()


def main(record):
    z=[q for k in FAMILIES for r in range(3) for q,_ in array(k,r)]
    if record:
        write_csv(INDEX,z)
    assert [q for k in FAMILIES for r in range(3) for q in design(k,r)]==z
    assert len({q["prompt"] for q in z})==18
    for k in FAMILIES:
        qs=[q for q in z if q["model"]==k]
        print(k,"prefill rows",sum(q["prefill"] for q in qs),"decode",sum(q["decode"] for q in qs),
              "calls",sum((1+q["decode"])*q["layers"] for q in qs))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    main(p.parse_args().record)
