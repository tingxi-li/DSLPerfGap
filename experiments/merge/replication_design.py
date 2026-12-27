"""Decisions on first-parent candidates. Preserve negative search results."""
import json
from .build import HERE
from .design import rank_grid, read
from .replication_frame import git
from .stats import write_csv

ACTIVE = {1746:"4bit dequantization", 368:"l2norm", 371:"group normalization"}
EXCLUDE = {
    76: "whitespace and cleanup, no change in CUDA code after ignoring whitespace",
    1360: "optimizer",
    1365: "optimizer",
    506: "saves auxiliary statistics for gradient computation",
    1615: "tuning and specialization reuse",
    1795: "tuning reuse",
    1852: "compilation reuse",
}


def audit(inputs):
    by = {}
    for r in read(HERE/"replication_frame.csv"):
        if r["match"]=="1":
            i=int(r["pr"])
            assert i not in by or by[i]["merge"]==r["merge"]
            by[i]=r
    assert set(ACTIVE)|set(EXCLUDE)==set(by)
    for i, r in sorted(by.items()):
        m=inputs[str(i)]
        assert m["merged"] and m["merge_commit_sha"]==r["merge"] and m["url"]==r["url"]
        yield dict(pr=i, repo=r["repo"], url=r["url"], before=git(r["repo"],"rev-parse",r["merge"]+"^1").strip(),
                   after=r["merge"], merged=m["merged_at"], head=m["head_sha"], base=m["base_sha"],
                   include=int(i in ACTIVE), operation=ACTIVE.get(i,""), exclusion=EXCLUDE.get(i,""))


def changes():
    return {int(x["pr"]):x for x in read(HERE/"replication.csv") if int(x["include"])}


def generate(pr):
    rows=[]
    def add(c, name, t, d, label, source, kind, doc):
        rows.append(dict(id=pr,index=len(rows),name=name,rows=t,span=d,width=d,
                         stratum=label,dev_source=source,documented=int(doc),
                         params=json.dumps(c,separators=(",",":")),family=kind))
    if pr==1746:
        for n,k,typ,bits,block,data in [
            (16384,16384,"f16","nf4",64,"uniform"),
            (1024,1024,"f16","nf4",64,"uniform"),
            (2048,2048,"f16","nf4",64,"uniform"),
            (4096,4096,"f16","nf4",64,"uniform"),
            (8192,8192,"f16","nf4",64,"uniform"),
            (1,1024,"f16","nf4",64,"uniform"),
            (1024,1023,"f16","nf4",64,"uniform"),
            (1024,1025,"f16","nf4",64,"uniform"),
            (4096,4096,"f16","fp4",64,"uniform"),
            (4096,4096,"f16","nf4",4096,"uniform"),
            (4096,4096,"bf16","nf4",64,"uniform"),
            (4096,4096,"f32","nf4",64,"uniform"),
            (4096,4096,"f16","nf4",64,"zeros")]:
            assert n*k%1024==0 and n*k%block==0
            add(dict(n=n,k=k,typ=typ,bits=bits,block=block,data=data),
                f"{n}x{k}_{typ}_{bits}_{block}_{data}",n,k,typ+"_"+bits,
                "dimensions","quantization",len(rows)<5)
    elif pr == 368:
        for t,d,typ in [
            (262144,128,"bf16"), (1,128,"bf16"), (16,128,"bf16"), (128,128,"bf16"),
            (2047,128,"bf16"), (2048,128,"bf16"), (2049,128,"bf16"),
            (4096,511,"bf16"), (4096,512,"bf16"), (4096,513,"bf16"),
            (4096,1024,"bf16"), (4096,64,"f16"), (4096,128,"f32")]:
            add(dict(t=t,d=d,typ=typ),f"{t}x{d}_{typ}",t,d,
                ("tile_" if d<=512 else "row_")+typ,"grid","normalization",
                t>=4096 and typ=="bf16" and d in (128,256,512,1024,2048))
    elif pr == 371:
        for t,d,g,typ in [
            (1024,128,4,"f32"),(1,128,4,"f32"),(16,128,4,"f32"),
            (512,128,4,"f32"),(513,128,4,"f32"),
            (1024,511,4,"f32"),(1024,512,4,"f32"),(1024,513,4,"f32"),
            (1024,16,4,"f32"),(1024,128,1,"f32"),(4096,64,1,"f32"),
            (1024,128,4,"f16"),(1024,128,4,"bf16")]:
            add(dict(t=t,d=d,g=g,typ=typ),f"{t}x{d*g}_g{g}_{typ}",t*g,d,
                ("tile_" if d<=512 else "row_")+typ,"grid","normalization",
                t==1024 and typ=="f32" and d*g in (64,128,512,1024,2048))
    else:
        raise ValueError(pr)
    assert len(rows)==len(set(r["name"] for r in rows))==13
    rank_grid(rows)
    return rows


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        with open(sys.argv[1]) as f:
            write_csv(HERE/"replication.csv",list(audit(json.load(f))))
    write_csv(HERE/"replication_inputs.csv",[x for pr in changes() for x in generate(pr)])
