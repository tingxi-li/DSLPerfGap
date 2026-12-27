"""Matched arguments across the complete A–F grids. See MATCH.md."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from statistics import median

from .analyze import DEFAULT, DEV, THRESH
from .build import HERE, RESULTS
from .design import read
from .stats import data, lower_rank, write_csv

PLANS = {"cohort":"workloads", **{k:k+"_inputs" for k in
         ("history","dispatch","lineage","native","replication")}}
N = sum(len(read(HERE/(name+".csv"))) for name in PLANS.values())
K = lower_rank(31, 4*N)
assert (N,K)==(1483,4)
GEOMETRY = set("""B M N BT L N_per_slice K H HV V rows channels h_size w_size t_size
append_len batch_size cache_t d data_shapes head_dim head_dim_ckv head_dim_kpe
head_size hidden hidden_dim hidden_size input_length item_size kv_len
max_num_blocks_per_req max_token_num n_rows n_token num_draft_tokens num_experts
num_kv_heads num_qo_heads num_heads num_query_heads num_reqs num_tokens n_expert
num_prompt_tokens num_output_tokens qweight_cols qweight_rows real_token_num seq_len
seq_lens seqlens size vocab_size m n t w e a b shape mult s kv q h pages v bins
num_seqs num_blocks max_seq_len num_channels n_hidden num_state_slots""".split())
FORMATS = {"quant_dtype","dtype","typ","bits","fmt","quant","weight_bits"}
LAYOUT = {"is_neox","layout","contiguous","is_scale_transposed","strided_mixed_qkv",
          "rowwise","pad","pitch","col","inter"}
DISTRIBUTION = {"random_frac","distribution","mismatch","data","std"}
OPTIONS = set("""apply_temperature beta greedy group_size has_z kind norm_before_gate
partial_rotary_factor sliding_window symmetric top_k topk use_alibi_slopes
top_p g block window mask use_tokens_per_batch page k renorm mixed gather p
mode splits fixed axes dim is_down has_zp num_groups has_bias is_rms_norm
soft_cap randind""".split())
CLASSES = ("geometry","precision","layout","distribution","setting")
SUBSETS = ("fields","single",*CLASSES,"adjacent","different_path","same_path")


def classify(study,i,key,x,y):
    values = (x,y)
    if key=="pattern":
        return "setting" if "minor" in values or "weighted" in values else "distribution"
    if key=="style":
        return "distribution" if set(values)=={"pair","repeat"} else "setting"
    if key=="bsz":
        return "layout" if 0 in values else "geometry"
    if key=="k":
        if (study=="cohort" and i in (9,36)) or (study=="history" and i==1485) or study=="native":
            return "setting"
        return "geometry"
    if key in GEOMETRY:
        return "geometry"
    if key in FORMATS:
        return "precision"
    if key in LAYOUT:
        return "layout"
    if key in DISTRIBUTION or (key=="mode" and study=="history" and i==5067):
        return "distribution"
    if key in OPTIONS:
        return "setting"
    raise ValueError((study,i,key,x,y))


def encoded(a):
    return json.dumps(a,sort_keys=True,separators=(",",":"),allow_nan=False)


def diff(x,y,loc=""):
    """Structure changes are ineligible, even if a single field changes."""
    if isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
        for j,(a,b) in enumerate(zip(x,y,strict=True)):
            yield from diff(a,b,f"{loc}[{j}]")
    elif isinstance(x,dict) and isinstance(y,dict) and x.keys()==y.keys():
        for k in sorted(x):
            yield from diff(x[k],y[k],f"{loc}.{k}")
    elif x!=y or type(x)!=type(y):
        structured=isinstance(x,(list,dict)) or isinstance(y,(list,dict))
        yield loc,x,y,structured


def adjacent(x,y):
    return all(type(v) is int for v in (x,y)) and abs(x-y)==1 and any(
        v>=8 and v&(v-1)==0 for v in (x,y))


def match(study,i,a,b):
    assert a.keys()==b.keys()
    fields = [k for k in sorted(a) if encoded(a[k])!=encoded(b[k])]
    out = dict(changes=len(fields),fields=" ".join(fields),single=0,coordinate="",
               dimension="",adjacent=0,x="",y="")
    if len(fields)!=1:
        return out
    key = fields[0]
    cells = list(diff(a[key],b[key],key))
    if len(cells)!=1 or cells[0][-1]:
        return out
    where,x,y,_ = cells[0]
    dim = classify(study,i,key,x,y)
    out.update(single=1,coordinate=where,x=encoded(x),y=encoded(y),dimension=dim,
               adjacent=int(dim=="geometry" and adjacent(x,y)))
    return out


def times(arm,i,cells,root):
    """Intervals used for all comparisons, including selected extremes."""
    for run in (1,2):
        z = [r for r in data(root/arm/f"{i}-{run}.jsonl.gz") if r["kind"]=="time"]
        assert sorted(r["index"] for r in z)==sorted(cells)
        for raw in z:
            r = cells[raw["index"]]
            t = raw["samples"]
            a = sorted(v/u for u,v in zip(t["old"],t["new"],strict=True))
            assert raw["valid"] and len(a)==31 and 0<a[0]<=a[-1] and median(a)==float(r[f"ratio{run}"])
            r[f"low{run}"],r[f"high{run}"] = a[K-1],a[-K]
            assert a[K-1] <= float(r[f"lo{run}"]) <= float(r[f"hi{run}"]) <= a[-K]


def compare(a,b):
    """Keep orientation fixed across both processes, no per-process extremizing."""
    def fold(high,low,field1,field2):
        return min(float(high[field1+str(k)])/float(low[field2+str(k)]) for k in (1,2))
    def gain(x,sim=False):
        return all(float(x[("high" if sim else "hi")+str(k)])<=1/DEV for k in (1,2))
    def loss(x,sim=False):
        return all(float(x[("low" if sim else "lo")+str(k)])>THRESH for k in (1,2))
    def material(x):
        return any(all(s*float(x[f"delta{k}"])>2 for k in (1,2)) for s in (-1,1))
    ab,ba = fold(a,b,"ratio","ratio"),fold(b,a,"ratio","ratio")
    lo1,lo2 = fold(a,b,"low","high"),fold(b,a,"low","high")
    observed,bound = max(ab,ba),max(lo1,lo2)
    reversal = (loss(a) and gain(b)) or (loss(b) and gain(a))
    stable = (loss(a,True) and gain(b,True)) or (loss(b,True) and gain(a,True))
    assert not stable or (bound>THRESH and reversal)
    assert bound<=observed
    return dict(observed=observed,lower=bound,higher="a" if ab>1 else "b" if ba>1 else "",
                certified_higher="a" if lo1>1 else "b" if lo2>1 else "",
                observed_gap=int(observed>THRESH),sensitive=int(bound>THRESH),
                material=int(bound>THRESH and (material(a) or material(b))),
                both_gain=int(bound>THRESH and gain(a) and gain(b)),
                both_stable_gain=int(bound>THRESH and gain(a,True) and gain(b,True)),
                reversal=int(reversal),stable_reversal=int(stable))


def contrasts(common,params,cells):
    """All pairs remain visible. No causal interpretation for a new value."""
    out=[]
    for j,k in combinations(sorted(cells),2):
        a,b=cells[j],cells[k]
        result=match(common["study"],common["id"],params[j],params[k])
        same=bool(a["stratum"]==b["stratum"])
        out.append(dict(**common,a=j,b=k,a_name=a["name"],b_name=b["name"],
                        dev=int(bool(int(a["dev"]) or int(b["dev"]))),
                        **result,different_path=int(not same),
                        **{f"{s}_{f}":r[f] for s,r in (("a",a),("b",b)) for f in
                           ("dev","stratum","ratio1","ratio2","low1","high1","low2","high2","harmed")},
                        **compare(a,b)))
    for x in out:
        x["closest"]=0
    failures=[]
    for j,r in cells.items():
        if int(r["harmed"]):
            options=[x for x in out if j in (x["a"],x["b"]) and x["reversal"]]
            close=min((x["changes"] for x in options),default=None)
            links=[x for x in options if x["changes"]==close]
            for edge in links:
                edge["closest"]=1
            failures.append(dict(**common,index=j,dev=r["dev"],name=r["name"],
                                 gains=len(options),fields_to_gain=close,
                                 nearest=" ".join(str(x["a"]+x["b"]-j) for x in links),
                                 single=int(any(x["single"] for x in links)),
                                 coordinate=" ".join(x["coordinate"] for x in links if x["single"])))
    return out,failures


def eligible(x,kind):
    if kind=="fields":
        return x["changes"]==1
    if not x["single"]:
        return False
    if kind in ("same_path","different_path"):
        return x["different_path"]==int(kind=="different_path")
    return kind=="single" or x["dimension"]==kind or (kind=="adjacent" and x["adjacent"])


def priority(x,kind):
    distance=Fraction(1)
    if kind in ("geometry","adjacent"):
        a,b=json.loads(x["x"]),json.loads(x["y"])
        if all(type(v) is int and v>0 for v in (a,b)):
            distance=Fraction(abs(a-b),max(a,b))
    return distance,x["a"],x["b"]


METRICS=("observed_gap","sensitive","material","both_gain","both_stable_gain","reversal","stable_reversal")


def aggregates(common,all_pairs):
    for scope in ("all","nondev"):
        pool=[x for x in all_pairs if scope=="all" or not x["dev"]]
        for kind in SUBSETS:
            edges=[x for x in pool if eligible(x,kind)]
            first=min(edges,key=lambda x:priority(x,kind),default={})
            best=max(edges,key=lambda x:x["lower"],default={})
            yield dict(**common,scope=scope,kind=kind,contrasts=len(edges),eligible=int(bool(edges)),
                       first_a=first.get("a"),first_b=first.get("b"),best_a=best.get("a"),best_b=best.get("b"),
                       best_lower=best.get("lower"),best_field=best.get("coordinate"),
                       **{k:int(any(x[k] for x in edges)) for k in METRICS},
                       **{"first_"+k:first.get(k,0) for k in METRICS})


def summarize(prs):
    groups=defaultdict(list)
    for p in prs:
        names=[p["study"]]
        if p["study"]=="cohort" and p["series"]=="new":
            names.append("new")
        if p["study"]=="native":
            names.append("native_new" if p["independent"] else "native_repeat")
        for name in names:
            for selection in (["complete","admitted"] if p["admitted"] else ["complete"]):
                groups[name,selection,p["scope"],p["kind"]].append(p)
    for (name,sel,scope,kind),g in groups.items():
        assert len({x["id"] for x in g})==len(g)
        yield dict(subset=name,selection=sel,scope=scope,kind=kind,n=len(g),
                   **{k:sum(x[k] for x in g) for k in ("eligible","contrasts",*METRICS)},
                   **{"first_"+k:sum(x["first_"+k] for x in g) for k in METRICS})


def main(replica=False,root=RESULTS,output=DEFAULT):
    dest=output/"replication" if replica else output
    pairs=read(dest/"pairs.csv")
    prs=read(dest/"prs.csv")
    if not replica:
        pairs.extend(read(dest/"native_cells.csv"))
        prs.extend(read(dest/"native_prs.csv"))
    queries=defaultdict(dict)
    for r in pairs:
        queries[r["study"],int(r["id"])][int(r["index"])]=r
    params=defaultdict(dict)
    for arm,source in PLANS.items():
        for r in read(HERE/(source+".csv")):
            a=json.loads(r["params"])
            a.pop("name",None)
            params[arm,int(r["id"])][int(r["index"])]=a
    all_edges,all_arm,all_loss=[],[],[]
    for p in prs:
        arm,i=p["study"],int(p["id"])
        assert (arm=="replication")==replica
        if not int(p["complete"]):
            continue
        g=queries[arm,i]
        z=params[arm,i]
        assert g.keys()==z.keys() and all(int(r["valid"]) for r in g.values())
        n_unique=len({encoded(a) for a in z.values()})
        same=sum(any(encoded(z[j])==encoded(z[k]) for k,q in g.items() if int(q["dev"]))
                 for j,r in g.items() if not int(r["dev"]))
        assert len(g)>1
        detail={k:p[k] for k in ("study","pr","project","url","operation")}
        common=dict(**detail,series=p.get("series",arm),id=i,n=len(g),unique=n_unique,
                    repeated_dev=same,admitted=int(p["primary"]),independent=int(p.get("independent",1)))
        times(arm,i,g,root)
        edges,loss=contrasts(common,z,g)
        all_edges.extend(edges)
        all_arm.extend(aggregates(common,edges))
        all_loss.extend(loss)
    total=list(summarize(all_arm))
    for table,data_rows in (("edges",all_edges),("prs",all_arm),("summary",total),("losses",all_loss)):
        if table=="losses" and not data_rows:
            # A valid panel with no losses still supplies a table header.
            header=list(all_edges[0])[:list(all_edges[0]).index("a")]
            columns=header+["index","dev","name","gains","fields_to_gain","nearest","single","coordinate"]
            (dest/"match_losses.csv").write_text(",".join(columns)+"\n")
        else:
            write_csv(dest/f"match_{table}.csv",data_rows)
    for r in total:
        if r["scope"]=="all" and r["selection"]=="complete" and r["kind"] in ("single","adjacent"):
            print(r["subset"],r["kind"],r["n"],r["eligible"],r["contrasts"],
                  *(r[k] for k in METRICS),"first",r["first_sensitive"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica",action="store_true")
    main(**vars(parser.parse_args()))
