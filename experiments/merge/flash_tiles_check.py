"""CPU checks of #3465 interventions, digests, compiled parameters and timers."""
from hashlib import sha256
import re

from .build import HERE
from .flash_tiles_design import ARM,BLOCKS,PHASES,PR,STEPS,seed,sequence
from .graph_report import by
from .lm_check import manifest
from .stats import data


def hexdigest(x):
    return isinstance(x,str) and bool(re.fullmatch("[0-9a-f]{64}",x))


def check_launch(q,k,v,cmd):
    a=ARM[k]
    assert (v["BLOCK_M"],v["BLOCK_N"],v["num_warps"],v["num_stages"])==(128,*a)
    assert int(v["causal"])==q["causal"] and not v["shared_kv"]
    assert hexdigest(v["cubin"]) and 0<v["regs"]<=255 and v["spills"]>=0
    t,=cmd
    assert t["kind"]==0 and "_flash_prefill_fwd_kernel" in t["kernel"] and not t["status"]
    assert t["block"]==[32*a[1],1,1] and t["grid"]==[q["ctas"]//q["h"],q["h"],1]
    assert t["shared"]==v["smem"]
    return dict(**v,threads=t["block"][0],grid_x=t["grid"][0],grid_y=t["grid"][1])


def check_schedule(q,phase):
    assert q["kind"]=="time" and q["phase"]==phase and q["inner"]==PHASES[phase]
    assert q["prep"]==("repeat" if phase=="series" else "evict") and q["wall_s"]>0
    assert set(q["samples"])==set(ARM)
    assert len(q["order"])==BLOCKS and all(sorted(z)==sorted(ARM) for z in q["order"])
    assert all(len(z)==BLOCKS and min(z)>0 for z in q["samples"].values())


def dimensions(q,meta):
    h,k,n,d,cap=[q[x] for x in ("h","kv","q","d","capacity")]
    assert meta["shapes"]==[[n,h,d]] and meta["types"]==["torch.float16"]
    assert meta["size"]==n*h*d
    for v in ("input","logical","prefix","reference"):
        assert hexdigest(meta[v])
    assert meta["strides"][:3]==[[h*d,d,1],[cap*d,d,1],[cap*d,d,1]]
    assert meta["strides"][3:]==[[1]]*4
    assert meta["pointers"]==[0]*7


def verify_groups(records):
    # At every adjacent pair all previous query, key and value rows
    # must match, including the order of dimensions.
    keys=("family","past","causal","mode")
    count=0
    for g in by(records,keys).values():
        at={v["q"]:v for v in g}
        assert len(at)==len(g)
        for i,t in at.items():
            if i-1 in at:
                assert t["prefix"]==at[i-1]["logical"]
                count+=1
    for g in by(records,("family","past","causal","q")).values():
        if len(g)>1:
            assert len(g)==3 and {v["mode"] for v in g}=={"aligned","fixed","dense"}
            assert all(len({v[k] for v in g})==1 for k in ("reference","logical"))
    assert count>=len(STEPS)*5
    return count


def parse(path,r,smoke=False):
    raw=data(path)
    assert raw[0]["seed"]==seed(r)
    for f in ("flash_tiles.py","flash_tiles_design.py","flash_tiles_grid.csv","FLASH_TILES.md",
              "lm_inputs.py","lm_extract.py","lm_frame.py","lm_design.py","lm_modules.csv","lm_pairs.csv",
              "lm.py","driver_graph.py"):
        assert raw[0]["digest"][f]==sha256((HERE/f).read_bytes()).hexdigest()
    info=raw[1]
    assert info["kind"]=="configuration" and (info["run"],info["smoke"])==(r,smoke)
    assert info["source"]==manifest()[PR] and info["arms"]=={k:list(v) for k,v in ARM.items()}
    assert raw[-2]["kind"]=="complete"
    groups=by(raw[2:-2],("position",))
    cases=sequence(r)
    assert len(groups)==raw[-2]["n"]==len(cases)
    records=[]
    measures={}
    coverage=[]
    failures=[]
    for i,q in enumerate(cases):
        key=dict(index=q["index"],run=r)
        batch=groups[i,]
        assert all(all(t[j]==a for j,a in key.items()) for t in batch)
        t,end=batch[0],batch[-1]
        assert t["kind"]=="case" and t["params"]==q
        assert end["kind"]=="finish" and end["elapsed"]>=t["setup"]>0
        assert sorted(t["modes"])==sorted(PHASES)
        modes=[] if smoke else t["modes"]
        assert [z["stage"] for z in batch if z["kind"]=="replay"]==["capture",*modes]
        assert [z["phase"] for z in batch if z["kind"]=="time"]==modes
        assert len(batch)==3+2*len(modes)
        for z in batch[1:-1]:
            if z["kind"]=="time":
                check_schedule(z,z["phase"])
                measures[q["index"],z["phase"]]=z["samples"]
            else:
                assert z["kind"]=="replay" and z["valid"]
                assert z["exact"]==dict.fromkeys(ARM,True)
        assert all(t[k]["old"]==t[k]["aa"] for k in ("nodes","compiler","checks"))
        assert end["outputs"]["old"]==end["outputs"]["aa"]
        meta=t["meta"]
        dimensions(q,meta)
        coverage.append(dict(**q,run=r,pool=info["pool"][q["family"]],setup=t["setup"],
                         elapsed=end["elapsed"],**{a:meta[a] for a in ("input","logical","reference","prefix")}))
        for k in ARM:
            evidence=check_launch(q,k,t["compiler"][k],t["nodes"][k])
            output=end["outputs"][k]
            assert hexdigest(output)
            check=t["checks"][k]
            valid=check["valid"]
            assert valid==(check["finite"] and not check["bad"] and check["fraction"]<=1)
            if not valid:
                failures.append((q["index"],k))
            records.append(dict(**key,arm=k,**evidence,output=output,valid=int(valid),
                                error=check.get("fraction"),max_abs=check.get("max_abs"),bad=check["bad"]))
    assert sorted(failures)==sorted(tuple(v) for v in raw[-2]["failures"])
    assert set(v["pool"] for v in coverage)==set(info["pool"].values()) and all(hexdigest(v) for v in info["pool"].values())
    verify_groups(coverage)
    return coverage,records,measures
