"""Record the quantitative PR-body inputs, separately from repository cases."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from .build import HERE
from .ggml_design import PUBLIC,case,inputs
from .ggml_frame import revisions
from .stats import write_csv


def anchored(pull,records):
    by_setting=defaultdict(list)
    for pr,keys in PUBLIC.items():
        record=records[pr]
        body=pull[str(pr)]["body"].replace("\r","")
        assert sha256(body.encode()).hexdigest()==record["body_sha256"]
        if pr==33137:
            for i,line in enumerate(body.splitlines(),1):
                hit=re.search(r"^\| (\d+) \| ([^|]+) \| .*->",line)
                if not hit:
                    continue
                n,device=int(hit[1]),hit[2]
                pairs=re.findall(r"([\d.]+) -> ([\d.]+)",line)
                assert len(pairs)==3
                for r,(a,b) in zip((1,512,2048),pairs,strict=True):
                    by_setting[pr,case(n,r),device].extend(((i,a),(i,b)))
            continue
        device={10441:"RTX 3090 Ti",18362:"not stated",18930:"RTX PRO 6000 Blackwell Max-Q"}[pr]
        for i,line in enumerate(body.splitlines(),1):
            hit=re.search(r"ne=\[([\d, ]+)\].*runs\s+-\s+([\d.]+) us/run",line)
            if hit:
                dims=tuple(map(int,hit[1].split(",")))
                by_setting[pr,case(*dims),device].append((i,hit[2]))
    for pr,keys in PUBLIC.items():
        assert {c for p,c,d in by_setting if p==pr}==set(keys)
    for (pr,key,device),obs in by_setting.items():
        # #10441 presents PR first, every other post gives parent first.
        (i,a),(j,b)=(obs[::-1] if pr==10441 else obs)
        ids=[row["index"] for row in inputs(pr) if row["public"] and
             tuple(row[k] for k in ("n","m","y","z","stride","k","dist"))==key]
        index,=ids
        yield dict(pr=pr,index=index,device=device,n=key[0],m=key[1],y=key[2],z=key[3],
                   old_line=i,new_line=j,old_us=a,new_us=b,ratio=float(b)/float(a),url=records[pr]["url"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--metadata",required=True,type=Path)
    a=p.parse_args()
    rows=list(anchored(json.loads(a.metadata.read_text()),revisions()))
    assert len(rows)==22
    write_csv(HERE/"ggml_public.csv",rows)
