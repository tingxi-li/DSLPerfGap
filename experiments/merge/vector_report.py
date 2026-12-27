"""vLLM #20331. Width controls, change in input-reading work, valid alignment pairs."""
from collections import defaultdict
from math import gcd
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import data,write_csv

READ={"old":1,"v1":1,"v4":4,"v8":8,"new":16}
DTYPES={"torch.float32":("fp32",4),"torch.float16":("fp16",2),"torch.bfloat16":("bf16",2)}


def count(n,offset,width):
    """Vectorized reduction only. Count distinct threads reading at least one element."""
    assert n>0 and width in (1,4,8,16)
    block=min(n,256)
    prefix=min(-offset%width,n)
    vec,tail=divmod(n-prefix,width)
    return min(block,max(prefix,vec,tail)),prefix,vec,tail


def geometry(t,h,offset,width):
    period=width//gcd(width,h)
    positions=[count(h,offset+i*h,width) for i in range(min(period,t))]
    repeats=[(t-i-1)//period+1 for i in range(len(positions))]
    assert sum(repeats)==t and all(c>0 for c in repeats)
    counts,lead,vec,tail=zip(*positions)
    scalars=sum(c*(a+b) for a,b,c in zip(lead,tail,repeats))
    vectors=sum(x*c for x,c in zip(vec,repeats))
    assert scalars+width*vectors==h*t
    return dict(block=min(h,256),reading_min=min(counts),reading_max=max(counts),
                reading_mean=sum(a*c for a,c in zip(counts,repeats))/t,
                aligned_whole=sum(c for a,b,c in zip(lead,tail,repeats) if (a,b)==(0,0)),
                scalar_elements=scalars,vector_count=vectors)


def inspect(root):
    axes={}
    denied=defaultdict(list)
    for r in range(3):
        log=data(root/"controls"/f"vector-{r}.jsonl.gz")
        assert log[1]["case"]=="vector" and not log[1]["smoke"]
        blocked=[z for z in log if z['kind']=='blocked']
        assert len(blocked)==8
        for z in blocked:
            assert z["offset"]==1 and z["reason"]=="int8_output_unaligned"
            denied[r].append(z["index"])
        seen=set()
        for z in log:
            if z["kind"]!="time":
                continue
            assert z["seed_case"]==12343+z["h"]*1000+10*z["t"]+r
            assert z["mod64"]==z["offset"]*DTYPES[z["dtype"]][1]
            ix=z["index"]
            key=ix,z["prep"]
            assert key not in seen
            seen.add(key)
            target=tuple(z[k] for k in ("t","h","dtype","symmetric","offset","phase"))
            assert target==axes.setdefault(ix,target)
        assert len(seen)==190
        assert set(axes).isdisjoint(denied[r]) and set(axes)|set(denied[r])==set(range(103))
    assert len(axes)==len(set(axes.values()))==95
    assert sorted(denied[0])==sorted(denied[1])==sorted(denied[2])
    return axes


def study(root=RESULTS,dest=ROOT):
    axes=inspect(root)
    binaries={(r["variant"],r["dtype"],int(r["symmetric"])):r for r in read(root/"int8_cubin.csv")}
    checks=[r for r in read(dest/"controls_mechanism_checks.csv") if r["case"]=="vector"]
    assert len(checks)==95*6*3 and all(r["valid"]==r["exact"]=="1" and r["output0_exact"]=="True" for r in checks)
    runs=[r for r in read(dest/"controls_mechanism_runs.csv") if r["case"]=="vector" and r["arm"]=="aa"]
    stable=defaultdict(list)
    for r in runs:
        stable[int(r["index"]),r["prep"]].append(1/1.05<float(r["ratio"])<1.05 or abs(float(r["delta"]))<2)
    assert len(stable)==190 and all(len(z)==3 for z in stable.values())
    raw=[r for r in read(dest/"controls_mechanism_summary.csv") if r["case"]=="vector" and r["baseline"]=="old"]
    geometry_rows=[]
    effects=[]
    for (i,prep),values in by(raw,("index","prep")).items():
        i=int(i)
        t,h,dt,s,offset,phase=axes[i]
        assert len(values)==5 and all(x["exact"]==x["valid"]=="1" for x in values)
        dtype=DTYPES[dt][0]
        shared=dict(index=i,phase=phase,dtype=dtype,t=t,h=h,symmetric=int(s),offset=offset)
        item=dict(**shared,prep=prep,aa=int(all(stable[i,prep])))
        index={r["arm"]:r for r in values}
        item["old_us"]=index["new"]["old_us"]
        for arm,width in READ.items():
            if prep=="evict":
                b=binaries[arm,dtype,int(s)]
                geometry_rows.append(dict(**shared,variant=arm,width=width,
                        **geometry(t,h,offset,width),**{k:b[k] for k in ("registers","static_shared","local","stack")}))
            if arm!="old":
                x=index[arm]
                item[arm+"_us"]=x["new_us"]
                for k in ("ratio","lower","upper","harmed","gain"):
                    item[arm+"_"+k]=x[k]
        effects.append(item)
    assert len(effects)==190 and len(geometry_rows)==475
    write_csv(dest/"vector_threads.csv",geometry_rows)
    write_csv(dest/"vector_effects.csv",effects)
    summaries=[]
    for group,values in by(effects,("phase","prep","dtype")).items():
        keep=[x for x in values if x["aa"]]
        assert keep
        for arm in ("new","v8","v4","v1"):
            harmed=[x for x in keep if int(x["new_harmed"])]
            summaries.append(dict(zip(("phase","prep","dtype"),group),arm=arm,n=len(values),stable=len(keep),
                loss=sum(int(x[arm+"_harmed"]) for x in keep),gain=sum(int(x[arm+"_gain"]) for x in keep),
                overlap=sum(int(x[arm+"_harmed"]) for x in harmed),
                cleared=sum(float(x[arm+"_upper"])<1.2 for x in harmed),
                median=median(float(x[arm+"_ratio"]) for x in keep)))
    write_csv(dest/"vector_counts.csv",summaries)


if __name__=="__main__":
    study()
