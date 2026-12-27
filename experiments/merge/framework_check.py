"""Offline validation of archived forward invocations and schedule fidelity."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .build import RESULTS
from .design import read
from .framework_design import ATTEMPT,BASE,DT,GROUPS,PHASES,frame,inp_seed,order,seed,verify
from .graph_report import by
from .stats import data


def sha(x):
    return sha256(x).hexdigest()


def validate_manifest(root=RESULTS):
    rows=read(root/"framework_builds.csv")
    registry=frame()
    assert len(rows)==len(ATTEMPT)*2
    assert {(int(x["pr"]),x["side"]) for x in rows}=={(p,a) for p in ATTEMPT for a in ("old","new")}
    assert len({(x["arch"],x["flags"],x["nvcc"],x["compiler"],x["host"],x["exports"]) for x in rows})==1
    types={}
    for row in rows:
        p=int(row["pr"])
        assert row["revision"]==registry[p][row["side"]]
        assert row["op"]==ATTEMPT[p] and "-arch=sm_"+row["arch"] in row["flags"]
        assert all(re.fullmatch("[a-f0-9]{64}",v) for v in (
            row["source"],row["library"],row["exports"],row["nvcc"],*json.loads(row["files"]).values()))
        assert types.setdefault(p,row["types"])==row["types"]
    for row in verify():
        assert DT[row["t"]] in types[row["pr"]].split("|")
    return rows


def node_key(node,detailed=False):
    if node["kind"]:
        return (node["kind"],)
    key=(0,node["kernel"],tuple(node["block"]),node["shared"])
    return key+(tuple(node["grid"]),) if detailed else key


def signature(items,detailed=False):
    return sha(json.dumps(sorted(node_key(node,detailed) for node in items)).encode())


def validate(c,nodes):
    p,n=c["pr"],c["n"]
    assert set(nodes)==set(BASE)
    assert signature(nodes["old"],True)==signature(nodes["aa"],True)
    for a in BASE:
        ks=[z for z in nodes[a] if z["kind"]==0]
        assert ks and all(v["status"]==0 and v["kernel"] and min(v["grid"]+v["block"])>0 and
                          len(v["block"])==len(v["grid"])==3 and v["shared"]>=0 for v in ks)
        merged=a=="new"
        names=" ".join(v["kernel"] for v in ks)
        if p==7381:
            assert sum(v["kind"]==2 for v in nodes[a])==1
        if p==10009:
            assert ("HeapTopKKernel" in names)==(c["k"]<=(32 if merged else 128))
        if p==30403:
            assert "EigenMetaKernel" in names
            cub=(n<=1024 and (not merged or c["m"]<=2048)) or c["k"]>=128 or c["k"]==n
            assert ("KeMatrixTopK" not in names)==cub
        if p==40941:
            radix=merged and c["m"]==1 and n>=1024
            assert ("RadixTopK" in names)==radix
            if radix:
                assert ("GatherCUDAKernel" in names)==bool(c["mode"])
                assert sum(v["kind"]==1 for v in nodes[a])==2*c["mode"]
        if p in (39167,43118):
            assert ("ln_fwd_1024_kernel" in names)==(n==1024 and (p==39167)==merged)
        if p==43226 and n==3072:
            assert ("fused_fast_ln_fwd_kernel" in names)==merged
        if p==50362:
            assert ("LayerNormFwdWithWelfor" in names)==(merged and c["flags"] and n<=1024)
        if p==46535:
            assert ("KeMatrixSoftmax" in names)==(merged and c["inner"]==1 and n>=100000)
        if p==72225:
            assert ("GatherCUDAKernel" in names)==(not merged and c["mode"]==1)
        if p==65711:
            assert len(ks)==1 and ks[0]["block"][0]==(512 if merged else 128)
        if p==78409 and not merged:
            assert "KeMatrixTopK" in names
    return {a:signature(nodes[a]) for a in BASE}


def numeric(q):
    if "fraction" in q:
        ok=q["fraction"] is not None and q["fraction"]<=1
        assert (q["peak"] is None)==(q["fraction"] is None)
    elif "peak" in q:
        ok=q["peak"]<=.501
    else:
        ok=q["changed"]==0
    assert ok==q["ok"]
    if "distribution" in q:
        assert q["distribution"]==all(q[k] is not None and q[k]<=.002 for k in ("mass","relative"))
    return ok


def check_result(c,quality,nodes):
    slots={"y"}
    if c["op"]=="topk":
        slots={"a"} if c["pr"]==10009 else {"a","y"}
    if c["op"] in ("layer","group","rms","fused_layer"):
        slots.add("a")
        if c["op"]!="rms":
            slots.add("b")
        if c["op"]=="fused_layer":
            slots.add("workspace")
    for a,z in quality.items():
        checked=z["checks"]
        assert set(checked)==slots
        correct={k:numeric(q) for k,q in checked.items()}
        assert z["conventional"]==all(correct.values())
        if c["pr"] in (76890,77337,78321):
            inverse=numeric(checked["b"]["inverse"])
            if nodes and not correct["b"] and inverse:
                assert any("fast_ln_v2" in v.get("kernel","") for v in nodes[a])
            correct["b"]=correct["b"] or inverse
        assert z["valid"]==all(correct.values())
    return all(z["valid"] for z in quality.values())


def inspect(c,group,smoke):
    """Validate individual records before summarizing anything."""
    head,*rest=group
    assert head["params"]==c and head["kind"]=="case"
    end=rest[-1]
    sets=[z for z in rest if z["kind"]=="setup"]
    timed=[z for z in rest if z["kind"]=="time"]
    attempts=[z for z in rest if z["kind"]=="check"]
    info,=sets if sets else [end]
    assert re.fullmatch("[a-f0-9]{64}",info["input_prefix"])
    nodes=info.get("nodes")
    traces=validate(c,nodes) if nodes else None
    valid=True
    for rec in attempts:
        q=rec["quality"]
        assert set(q)==set(BASE) and set(rec["duplicate_equal"])==set(q["old"]["checks"])
        ok=check_result(c,q,nodes)
        assert rec["valid"]==(ok and rec["guards"] and rec["intact"])
        valid=valid and rec["valid"]
    if sets:
        assert end["kind"]=="finish" and bool(end["valid"])==valid
        assert set(z["phase"] for z in timed)==(set() if smoke else set(PHASES))
        assert len(timed)==(0 if smoke else len(PHASES))
        assert [z["stage"] for z in attempts]==["initial","captured",*[z["phase"] for z in timed]]
        assert [z["kind"] for z in rest]==["check","check","setup",*["time","check"]*len(timed),"finish"]
        for z in timed:
            assert z["prep"]=="evict" and z["inner"]==1 and set(z["samples"])==set(BASE)
            assert len(z["order"])==31 and all(sorted(a)==sorted(BASE) for a in z["order"])
            assert all(len(u)==31 and all(math.isfinite(t) and t>0 for t in u) for u in z["samples"].values())
    else:
        assert end["kind"]=="invalid" and not timed
        if end["reason"]=="vector_alignment":
            assert not attempts and c["pr"]==46535 and c["m"]>1 and c["n"]>=100000 and c["inner"]==1
            assert end["row_bytes"]==c["n"]*(2 if c["t"]=="f16" else 4) and end["row_bytes"]%16
            assert set(end["attempts"])=={"old","aa"}
            check_result(c,end["attempts"],None)
        elif end["reason"]=="launch":
            assert not attempts and set(end["attempts"])==set(BASE)
            launches=list(end["attempts"].values())
            assert any(q["code"] for q in launches)
            assert all(q["code"] in (0,1,9,701) and q["last"] in (q["code"],0) for q in launches)
        else:
            assert not valid and end["reason"]==attempts[-1]["stage"]
            assert [z["stage"] for z in attempts] in (["initial"],["initial","captured"])
        valid=False
    assert end["elapsed"]>0
    allarms=[v for z in attempts for v in z["quality"].values()]
    return dict(valid=int(valid),ordinary=int(valid and all(a["conventional"] for a in allarms)),
                distribution=int(valid and all(a["checks"].get("y",{}).get("distribution",True) for a in allarms)),
                duplicate=int(valid and all(all(s["duplicate_equal"].values()) for s in attempts)),
                error="" if valid else end.get("reason","after"),setup=info if sets else None,signatures=traces,
                checks=attempts,times={v["phase"]:v for v in timed},seconds=end["elapsed"],details=end.get("attempts"))


def load(root,group,r,manifest,logs=None):
    smoke=logs is not None
    path=(logs or root/"framework")/f"{group}-{r}.jsonl.gz"
    raw=data(path)
    env,header=raw[:2]
    assert env["seed"]==seed(group,r)
    assert header["kind"]=="change" and header["run"]==r and header["group"]==group and header["smoke"]==smoke
    assert header["builds"]==manifest and header["build_sha256"]==sha((root/"framework_builds.csv").read_bytes())
    assert header["cudnn"]>0
    expected=order(group,r)
    assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==len(expected)
    records=by(raw[2:-2],("pr","index"))
    bad=[]
    for i,(c,((p,j),bag)) in enumerate(zip(expected,records.items(),strict=True)):
        assert p==c["pr"] and j==c["index"] and all(z["pos"]==i and z["run"]==r for z in bag)
        assert bag[0]["input_seed"]==inp_seed(c,r)
        result=inspect(c,bag,smoke)
        if not result["valid"]:
            bad.append([p,j])
        yield c,result
    assert raw[-2]["failures"]==bad


def preflight(logs,root=RESULTS):
    manifest=validate_manifest(root)
    for group in GROUPS:
        cells=list(load(root,group,3,manifest,logs))
        print(group,len(cells),Counter(q["error"] for _,q in cells),
              "distribution",sum(q["valid"]-q["distribution"] for _,q in cells),
              "auxiliary",sum(q["valid"]-q["ordinary"] for _,q in cells))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path,required=True)
    preflight(p.parse_args().smoke)
