"""Agreement across precisions and the corresponding old/new sign tests. CACHE_DTYPE.md."""
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .build import RESULTS
from .graph_report import ROOT
from .kv_report import mixed
from .stats import data, write_csv


def ident(x):
    return (",".join(map(str,x["totals"])),x["heads"],",".join(map(str,x["lengths"])))


def paired_scores(records,replica,r):
    assert records[0]["seed"]==replica[0]["seed"] and not replica[1]["smoke"]
    assert all(records[1][k]==replica[1][k] for k in ("hashes","infra"))
    replays={("torch.bfloat16" if i==0 else "torch.float16",ident(t),t["arm"]):
             t["reference"]["rel_l2"] for i,series in enumerate((records,replica)) for t in series
             if t["kind"]=="check" and t["phase"]=="combined" and t["arm"] in ("old","new")}
    assert len(replays)==2*16*2
    shifted={ident(t):t for t in replica if t["kind"]=="reference_shift"}
    matched={ident(t):t for t in replica if t["kind"]=="common"}
    assert len(shifted)==len(matched)==16
    seen={}
    for row in replica:
        if row["kind"]!="accuracy":
            continue
        cell=ident(row)
        a,b,c=cell
        dtype=row["dtype"]
        assert dtype in ("torch.bfloat16","torch.float16")
        common=matched[cell] if dtype=="torch.bfloat16" else row
        assert common["to_fp32"]==seen.setdefault(cell,common["to_fp32"])
        assert matched[cell]["dtype"]=="torch.bfloat16"
        out=dict(run=r,cache=a,heads=b,query=c,dtype=dtype.split(".")[-1])
        for k in ("to_fp32","rounded","old_to_double","new_to_double",
                  "old_to_rounded","new_to_rounded","pair"):
            assert isfinite(row[k]) and row[k]>=0
            out[k]=row[k]
            assert isfinite(common[k]) and common[k]>=0
            out["common_"+k]=common[k]
        out["shift_rel"]=shifted[cell]["relative"]
        out["shift_max"]=shifted[cell]["maximum"]
        assert isfinite(out["shift_rel"]) and isfinite(out["shift_max"])
        for arm in ("old","new"):
            original=replays.pop((dtype,cell,arm))
            current=row[arm]["rel_l2"]
            assert row[arm]["finite"] and abs(current-original)<1e-6
            out[arm+"_replay"]=current
            out[arm+"_common"]=common[arm]["rel_l2"]
            assert common[arm]["finite"]
            out[arm+"_timed"]=original
            out[arm+"_drift"]=abs(current-original)
        out.update(common2=int(max(out["old_common"],out["new_common"])<=.002),
                   common2_double=int(max(common["old_to_double"],common["new_to_double"])<=.002),
                   cast2=int(out["rounded"]<=.002),
                   pass2=int(max(out["old_timed"],out["new_timed"])<=.002),
                   pass2_double=int(max(out["old_to_double"],out["new_to_double"])<=.002))
        yield out
    assert not replays and len(seen)==16


def projection(records,run):
    names=set("query key_cache value_cache key_cache_paged value_cache_paged key value".split())
    seen=set()
    for row in records:
        if row["kind"]!="projection":
            continue
        j=row["draw"]
        assert j not in seen
        seen.add(j)
        counts=row["counts"]
        assert set(counts)==names
        for k,v in counts.items():
            if k.endswith("_paged"):
                assert v==counts[k[:-6]]
            assert 0<=v["changed"]<=v["elements"] and 0<=v["maximum"]<=2**-25
            assert (v["maximum"]==0)==(v["changed"]==0)
            yield dict(run=run,draw=j,name=k,primary=int(k in ("query","key_cache","value_cache")),**v)
    assert seen=={0,1}


def confirm(dtype, summary, checks):
    idx={}
    for r in checks:
        key=(*ident(r),r["phase"],r["arm"])
        assert r["run"] not in idx.setdefault(key,{})
        valid=r["passed"]
        if r["phase"]!="write":
            valid=valid and r["parent_exact"] and r["reference"]["rel_l2"]<=.002
        idx[key][r["run"]]=valid
    for y in summary:
        key=tuple(y[k] for k in ("cache","heads","query","phase"))
        p,q=(idx[key+(y[k],)] for k in ("baseline","arm"))
        assert p.keys()==q.keys()=={0,1,2}
        valid=all(p.values()) and all(q.values())
        assert not valid or y["valid"]
        yield dict(dtype=dtype,**y,valid2=int(valid),
                   harm2=int(valid and y["harm20"]),gain2=int(valid and y["gain10"]))


def report(root=RESULTS,dest=ROOT):
    scores,shifts=[],[]
    checks={"bfloat16":[],"float16":[]}
    with TemporaryDirectory() as staging:
        folder=Path(staging)
        (folder/"kv_history").mkdir()
        for r in (0,1,2):
            fn=f"mixed-{r}.jsonl.gz"
            a,b=[data(root/name/fn) for name in ("kv_history","cache_dtype")]
            shifts.extend(projection(b,r))
            scores.extend(paired_scores(a,b,r))
            for dtype,items in zip(checks,(a,b),strict=True):
                checks[dtype].extend(x for x in items if x["kind"]=="check")
            (folder/"kv_history"/fn).symlink_to((root/"cache_dtype"/fn).resolve())
        base=mixed(root,folder/"bf")
        altered=mixed(folder,folder/"fp")
    def key(x):
        return tuple(x[k] for k in ("cache","heads","query","phase","prep","arm","baseline"))
    assert len(base)==len(altered)==len(set(map(key,base))) and set(map(key,base))==set(map(key,altered))
    results=[]
    for dtype,summary in zip(checks,(base,altered),strict=True):
        records=list(confirm(dtype,summary,checks[dtype]))
        selection=[x for x in records if x["baseline"]=="old" and x["arm"]=="new"
                   and x["phase"]=="combined" and x["prep"]=="evict"]
        assert len(selection)==16 and len(scores)==96
        print(dtype,len(selection),sum(x["valid2"] for x in selection),"pass .002",
              sum(x["harm2"] for x in selection),"loss",sum(x["gain2"] for x in selection),"gain")
        results.extend(records)
    write_csv(dest/"cache_dtype_projection.csv",shifts)
    write_csv(dest/"cache_dtype_agreement.csv",scores)
    write_csv(dest/"cache_dtype_comparisons.csv",results)


if __name__=="__main__":
    report()
