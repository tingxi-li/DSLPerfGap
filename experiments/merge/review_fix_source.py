"""Git identities and code-equivalence checks for the two changes under review."""
import ast
from datetime import datetime
from hashlib import sha256
import re

from .build import HERE
from .design import read
from .lineage_design import git,PATHS
from .stats import write_csv


ROWS=HERE/"review_fix_sources.csv"
COMMITS={
    "base":"471ae1b32c44d630d23a984597280e9516866513",
    "draft":"7c5f4c387746897eda55998081067a4a29d378f8",
    "grid":"91f1395c5ba24be07b8373389d05dd3382e4184f",
    "fixed":"9c8e151c7c9c759eb744df673caabb726e5249c7",
    "head":"86ec68ef5f055fdf4b0781dfafa180c4075b20c9",
    "parent":"1918da6349f9be1c62315503e1a7458a3957bc5f",
    "landed":"e2d88a64f05dec87a23980a52215eb1491b44421",
}
ATTENTION=PATHS["decode"][1]
FILES=dict(attention=ATTENTION,metadata=ATTENTION.replace("decode_attention","metadata"),
           score=ATTENTION.replace("decode_attention","score_mod"),
           backend="python/sglang/srt/layers/attention/triton_backend.py")
HASHES=tuple(FILES)+("path_digest","kernel1","kernel2","launch1","launch2")
PR="https://github.com/sgl-project/sglang/pull/47410"


def digest(s):
    return sha256(s.encode()).hexdigest()


def snapshot(key,sha):
    def query(*args):
        return git("sglang",*args)
    data={k:query("show",sha+":"+v) for k,v in FILES.items()}
    code=data["attention"]
    start=code.index("from typing ")
    stop=code.index("_LEAN_BLOCK_M =",start)
    assert start<code.index("def decode_attention_fwd(")<stop
    fns={t.name:t for t in ast.parse(code).body if isinstance(t,ast.FunctionDef)}
    def function(name):
        a=fns[name]
        begin=min([v.lineno for v in a.decorator_list]+[a.lineno])-1
        return digest("".join(code.splitlines(True)[begin:a.end_lineno]))
    return dict(name=key,commit=sha,parents=query("show","-s","--format=%P",sha).strip(),
                time=query("show","-s","--format=%cI",sha).strip(),
                **{k:digest(v) for k,v in data.items()},
                path_digest=digest(code[start:stop]),
                kernel1=function("_fwd_grouped_kernel_stage1"),kernel2=function("_fwd_kernel_stage2"),
                launch1=function("_decode_grouped_att_m_fwd"),launch2=function("_decode_softmax_reducev_fwd"))


def validate(records):
    assert {t["name"]:t["commit"] for t in records}==COMMITS and len(records)==len(COMMITS)
    index={t["name"]:t for t in records}
    for v in records:
        assert all(re.fullmatch("[0-9a-f]{64}",v[k]) for k in HASHES)
        assert datetime.fromisoformat(v["time"]).tzinfo
    assert index["draft"]["parents"].split()[1]==COMMITS["base"]
    assert index["grid"]["parents"]==COMMITS["draft"]
    assert index["fixed"]["parents"]==COMMITS["grid"]
    assert index["head"]["parents"].split()[0]==COMMITS["fixed"]
    assert index["landed"]["parents"]==COMMITS["parent"]
    assert index["head"]["attention"]==index["landed"]["attention"]
    for c in ("score","metadata"):
        assert len({t[c] for t in records})==1
    for older,newer in (("base","parent"),("fixed","landed")):
        assert index[older]["path_digest"]==index[newer]["path_digest"]
    d,g,f=(index[k] for k in ("draft","grid","fixed"))
    assert d["launch1"]!=g["launch1"]==f["launch1"]
    assert d["kernel1"]==g["kernel1"]==f["kernel1"]
    for c in ("kernel2","launch2"):
        assert d[c]==g[c]!=f[c]
    meta,=[v for v in read(HERE/"accounts.csv") if v["url"]==PR]
    assert (meta["api_commit"],meta["head_sha"])==(COMMITS["landed"],COMMITS["head"])
    return index


def check():
    verified=[snapshot(key,sha) for key,sha in COMMITS.items()]
    validate(verified)
    assert verified==read(ROWS)
    return verified
