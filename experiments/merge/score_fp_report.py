"""K3c. Audit FP32 runs and compare inference outcomes under a matched design."""
from argparse import ArgumentParser
from pathlib import Path

from .aten_frame import digest
from .build import HERE, RESULTS
from .design import read
from .graph_report import ROOT,by
from .score_fp_design import grid,order,seed
from .score_path_assets import MODELS
from .score_path_check import builds,parse
from .score_path_design import FULL,LOCAL,PHASES,TEXT,compare
from .score_path_report import results,forecast,exposure,offsets,verify_all
from .stats import data,write_csv

MATCH=("model","mode","n","q","prefix","rows","heads","kv","width","layers")
TESTS=(*MATCH,"phase","base","arm","pr")


def reuse(q):
    return int(q["model"]=="q3" and int(q["prefix"])>=8000)


def placement(raw,k,r):
    setups=[t for t in raw if t.get("kind")=="setup"]
    for q,t in zip(order(k,r),setups,strict=True):
        assert t["index"]==q["index"]
        for ph,arms in t["plans"].items():
            for m in arms.values():
                if reuse(q) and ph=="full":
                    assert m["cache_audit"]==dict(bindings=q["layers"],concats=2*q["layers"],
                         elements=2*q["layers"]*q["kv"]*q["n"]*q["width"],kv=True,logits=True,launches=True)
                else:
                    assert "cache_audit" not in m


def collect(root,libs,keys=MODELS,smoke=False):
    records,plans,checks,runs=[],[],[],[]
    for k in keys:
        for r in range(1 if smoke else 3):
            path=root/f"{k}-{r}.jsonl.gz"
            raw=data(path)
            for f in ("SCORE_FP.md","score_fp.py","score_fp_design.py","score_memory.py","SCORE_MEMORY.md"):
                assert raw[0]["digest"][f]==digest((HERE/f).read_bytes())
            placement(raw,k,r)
            del raw
            runs.extend(parse(path,k,r,libs,plans,checks,records,smoke,grid=grid,order=order,seed=seed))
        if smoke:
            z=[v for v in checks if v["model"]==k]
            g=[s for s in plans if s["model"]==k]
            print(k,len(grid(k)),"settings",len(z),"checks",sum(not v["valid"] for v in z),"out",
                  sum(v["arm"]=="default" and v["bypass"] for v in g),"bypass",
                  round(max(v["allocated"] for v in g)/2**30,2),"GiB allocated",flush=True)
    if smoke:
        assert not runs
    else:
        verify_all(records,plans)
        assert len(records)==sum(len(grid(k)) for k in keys)*9==324
        assert len(checks)==len(plans)*3==len(records)*(len(FULL)+len(LOCAL)*2)
    return dict(records=records,nodes=plans,checks=checks,runs=runs)


def pair_up(rows,fields):
    # Match the original on-disk CSV with typed rows from this analysis.
    index={}
    for v in rows:
        key=tuple(str(v[k]) for k in fields)
        index.setdefault(key,{})
        assert v["dtype"] not in index[key]
        index[key][v["dtype"]]=v
    for key,pair in sorted(index.items()):
        assert set(pair)=={"bf16","fp32"}
        yield dict(zip(fields,key,strict=True)),pair["bf16"],pair["fp32"]


def assert_same(records):
    ids=[]
    for header,x,y in pair_up(records,(*MATCH,"run","request","doc")):
        for f in ("token_hash","ids","model_sha","eager"):
            assert x[f]==y[f] and len(x[f])==64
        ids.append(dict(**header,fp32_reuse=reuse(header),ids=x["ids"],tokens=x["token_hash"],bf16_index=x["index"],fp32_index=y["index"]))
    return ids


def matched(cells):
    keep=("eligible","strict","argmax","valid","ratio","ratio_lo","ratio_hi","aa_abs","delta",
          "slow20","fast10","slow2","fast2","near2")
    for q,x,y in pair_up(cells,TESTS):
        valid=int(x["eligible"]) and int(y["eligible"])
        row=dict(**q,fp32_reuse=reuse(q),eligible=int(valid),bf16_index=x["index"],fp32_index=y["index"],fp32_source=y["source"])
        for d,v in (("bf16",x),("fp32",y)):
            row.update({d+"_"+f:v[f] for f in keep})
        row.update(ratio_shift=(float(y["ratio"])-float(x["ratio"])) if valid else "",
                   delta_shift=(float(y["delta"])-float(x["delta"])) if valid else "")
        yield row


def main(root=RESULTS,dest=ROOT):
    out=collect(root/"score_fp",builds(root))
    out["cells"]=list(results(out["runs"]))
    out["forecast"]=list(forecast(out["runs"]))
    out["errors"]=list(offsets(out["forecast"]))
    out["scenarios"]=list(exposure(out["cells"],out["nodes"]))
    for t,items in out.items():
        write_csv(dest/f"score_fp_{t}.csv",items)
    def joint(key):
        return [dict(z,source="K3b") for z in read(dest/f"score_path_{key}.csv")]+[
                dict(z,source="K3c") for z in out[key]]
    ids=assert_same(joint("records"))
    all_cells=list(matched(joint("cells")))
    count=sum(len(list(compare(p))) for p in PHASES)
    assert len(ids)==38*9 and len(all_cells)==38*count
    assert sum(z["fp32_source"]=="K3b" for z in all_cells)==2*count
    fp=[z for z in joint("scenarios") if z["dtype"]=="fp32"]
    assert len(fp)==38*len(TEXT)
    for z in fp:
        z["fp32_reuse"]=reuse(z)
    assert sum(reuse(z) for z in fp)==5*len(TEXT)
    assert len(list(pair_up(joint("scenarios"),(*MATCH,"pr"))))==len(fp)
    write_csv(dest/"score_fp_matched_ids.csv",ids)
    write_csv(dest/"score_fp_paired.csv",all_cells)
    write_csv(dest/"score_fp_series.csv",fp)
    print("K3c",len(ids),"paired inputs",len(all_cells),"paired contrasts")
    for p in TEXT.values():
        cmp=[z for z in all_cells if z["pr"]==str(p) and z["phase"]=="full" and z["arm"].endswith("_new")]
        assert len(cmp)==38
        print(p,"full eligibility BF16, FP32, common",
              *(sum(int(q[t]) for q in cmp) for t in ("bf16_eligible","fp32_eligible","eligible")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--only",nargs="+",choices=MODELS)
    args=p.parse_args()
    if args.smoke:
        collect(args.smoke,builds(RESULTS),args.only or MODELS,True)
    else:
        main()
