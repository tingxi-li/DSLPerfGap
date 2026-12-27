"""Descriptive follow-up on the frozen Paddle panels. Does a branch explain a slowdown?

No additional screening examples or independent PRs. Compare reduction
parallelism directly, hold inputs fixed over k, then check the branch
intervention on both sides of every adjacent width and row pair.
"""
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import data,pair,write_csv


def softmax(src, cells):
    raw={}
    for r in range(3):
        for t in data(src/"fw_dispatch"/("38602-"+str(r)+".jsonl.gz")):
            if t["kind"]!="time":
                continue
            assert t["run"]==r
            samples=t["samples"]
            key=r,str(t["index"]),t["phase"]
            assert key not in raw
            raw[key]=pair(samples["x4"],samples["x4wide"])
    for (_,i,phase),bag in sorted(by([t for t in cells if t["pr"]=="38602"],("pr","index","phase")).items()):
        a={t["arm"]:t for t in bag}
        v,w=a["x4"],a["x4wide"]
        assert v["route"]=="4x32"
        assert w["route"]=="4x"+str(min(256,int(w["n"])))
        x=[raw[r,i,phase] for r in range(3)]
        lo=min(t["lo"] for t in x[1:])
        hi=max(t["hi"] for t in x[1:])
        yield dict(index=i,phase=phase,t=v["t"],m=v["m"],n=v["n"],inner=v["inner"],grid=v["grid"],wide_grid=w["grid"],same_grid=int(v["grid"]==w["grid"]),
                   x4=v["ratio"],wide=w["ratio"],stable=w["stable"],lower=lo,upper=hi,
                   x4_harm=v["harm"],wide_harm=w["harm"],x4_gain=v["gain"],wide_gain=w["gain"],
                   ratio=median(t["ratio"] for t in x),delta=median(t["delta"] for t in x),
                   faster=int(hi<1/1.1 and int(w["stable"])),slower=int(lo>1.20 and int(w["stable"])))


def both(bag, key=""):
    return int(any(int(t[key+"harm"]) for t in bag) and any(int(t[key+"gain"]) for t in bag))


def changing_k(cells,checks):
    lookup={(v["index"],v["run"]):v["x_digest"] for v in checks if v["pr"]=="78409"}
    items=[t for t in cells if t["pr"]=="78409"]
    for (phase,m,n),bag in sorted(by(items,("phase","m","n")).items()):
        digests=[]
        for r in range(3):
            unique,={lookup[t["index"],str(r)] for t in bag}
            digests.append(unique)
        assert len(set(digests))==3
        row=dict(phase=phase,m=m,n=n,**{"digest"+str(i):v for i,v in enumerate(digests)})
        for arm in ("new","twin","single","multi"):
            g=sorted((v for v in bag if v["arm"]==arm),key=lambda t:int(t["k"]))
            k="|".join(t["k"] for t in g)
            assert row.setdefault("ks",k)==k and len(g)>=3
            label=arm+"_"
            row[label+"route"],={t["route"] for t in g}
            row[label+"both"]=both(g)
            row[label+"strict_both"]=both(g,"strict_")
            for f in ("harm","gain"):
                row[label+f]="|".join(t["k"] for t in g if int(t[f]))
            row[label+"end_ratio"]=float(g[-1]["new_us"])/float(g[0]["new_us"])
            if arm=="new":
                row["parent_end_ratio"]=float(g[-1]["old_us"])/float(g[0]["old_us"])
                row["matched_flip"]=int(int(g[-1]["gain"]) and int(g[0]["harm"]))
        yield row


def borders(cells,adjacent):
    index={(t["phase"],t["index"],t["arm"]):t for t in cells if t["pr"]=="78409"}
    for item in adjacent:
        a,b=item["left"],item["right"]
        row=dict(item)
        for arm in ("new","single","multi"):
            x,y=[index[item["phase"],idx,arm] for idx in (a,b)]
            assert x["k"]==y["k"]==item["k"]
            row[arm+"_harm_flip"]=int(x["harm"]!=y["harm"])
            row[arm+"_both"]=both((x,y))
            row[arm+"_strict_both"]=both((x,y),"strict_")
        yield row


def main(root=RESULTS,dest=ROOT):
    cells=read(dest/"fw_dispatch_inputs.csv")
    checks=read(dest/"fw_dispatch_checks.csv")
    assert len(checks)==3*672 and all(int(t["valid"]) for t in checks)
    for key,stream,n in (("softmax",softmax(root,cells),240),("k",changing_k(cells,checks),122),
                         ("borders",borders(cells,read(dest/"fw_dispatch_adjacent.csv")),186)):
        items=list(stream)
        assert len(items)==n
        write_csv(dest/("fw_dispatch_"+key+".csv"),items)


if __name__=="__main__":
    main()
