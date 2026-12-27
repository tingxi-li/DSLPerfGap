"""Within-list transport of performance thresholds. See RETENTION.md."""
from collections import Counter
from math import isfinite
from statistics import geometric_mean
from pathlib import Path

from .build import RESULTS
from .design import read
from .graph_report import by
from .simultaneous import LATE, planned, raw, row_key
from .stats import lower_rank, pair, write_csv

PASS, LIMIT = 1/1.10, 1.20
CUTS = {"gate":PASS,"parent":1.,"ceiling":LIMIT}
RULES = ("none","mean","sum","maximum","mean_guard","sum_guard","every")
FRAMES = "ABCDEFIJKLM"
METHODS = ("ordinary","joint","both")
PLANNED = 2170
FAMILY = (PLANNED+16*sum(LATE.values()))*4
RANK = lower_rank(31,FAMILY)


def status(low, high, cut):
    """Replicated counterexample, uniform upper bound, or neither."""
    assert 0 < low <= high and isfinite(high)
    if high<=cut:
        return "supported"
    if low>cut:
        return "contradicted"
    return "undecided"


def block_limits(z,old):
    sample=z["samples"]
    assert 31==len(z["order"])==len(sample[old])==len(sample["new"])
    assert all(sorted(seq)==sorted(sample) for seq in z["order"])
    obs=pair(sample[old],sample["new"])
    r=sorted(y/x for x,y in zip(sample[old],sample["new"],strict=True))
    assert r[RANK-1]<=obs["lo"]<=obs["ratio"]<=obs["hi"]<=r[-RANK]
    return dict(obs,low=r[RANK-1],high=r[-RANK])


def base(items,root):
    """Recover both confirmations, including the second parent where available."""
    keys={row_key(t) for t in items}
    assert len(keys)==len(items)
    src={p:raw(root,keys,p) for p in (1,2)}
    for t in items:
        k=row_key(t)
        assert all(int(t[j])==1 for j in ("in_denominator","selected","admitted","eligible"))
        assert not int(t["dev"])
        tags={j:t[j] for j in ("frame","identifier","pr","url","index","op","ratio0","old_us0",
                               "new_us0","confirmed","joint","log0","log1","log2")}
        for r in (1,2):
            series=src[r][k]
            for d in ("old","aa") if k[0] in LATE else ("old",):
                stats=block_limits(series,d)
                if d=="old":
                    for j in ("old_us","new_us","lo","hi","ratio","delta"):
                        assert stats[j]==float(t[j+str(r)]),(k,r,j)
                prefix="" if d=="old" else "aa_"
                tags.update({prefix+j+str(r):stats[j] for j in ("lo","hi","low","high","ratio")})
        assert (min(tags["lo1"],tags["lo2"])>LIMIT)==bool(int(t["confirmed"]))
        assert (min(tags["low1"],tags["low2"])>LIMIT)==bool(int(t["joint"]))
        yield tags


def bounds(method):
    assert method in METHODS
    a,b=("lo","hi") if method=="ordinary" else ("low","high")
    for p in ("","aa_") if method=="both" else ("",):
        for r in ("1","2"):
            yield p+a+r,p+b+r


def classify(items,method):
    fields=list(bounds(method))
    for t in items:
        low=min(t[k] for k,_ in fields)
        high=max(t[k] for _,k in fields)
        yield dict(t,minimum=low,maximum=high,method=method,
                   **{col:status(low,high,cut) for col,cut in CUTS.items()})


def profile(items,method):
    """Each input has a separate minimum lower and maximum upper bound."""
    assert items and all(t["method"]==method for t in items)
    a=max(items,key=lambda t:(t["minimum"],-int(t["index"])))
    b=max(items,key=lambda t:(t["maximum"],-int(t["index"])))
    v=dict(method=method,L=a["minimum"],U=b["maximum"],index_L=a["index"],index_U=b["index"])
    for col,cut in CUTS.items():
        v[col]=status(v["L"],v["U"],cut)
        counts=Counter(t[col] for t in items)
        for key in ("supported","contradicted","undecided"):
            v[col+"_"+key]=counts[key]
        assert (v[col]=="supported")==all(q[col]=="supported" for q in items)
        assert (v[col]=="contradicted")==any(q[col]=="contradicted" for q in items)
    # The product bound is calculated within each process and denominator.
    v["geo_low"]=min(1/geometric_mean(t[k] for t in items) for _,k in bounds(method))
    v["geo_high"]=max(1/geometric_mean(t[k] for t in items) for k,_ in bounds(method))
    assert 1/v["U"]<=v["geo_low"]+1e-12 and v["geo_low"]<=v["geo_high"]
    v["geo_supported"]=int(v["geo_low"]>=1.10)
    v["coexist"]=int(v["geo_supported"] and v["ceiling"]=="contradicted")
    v["gain_and_loss"]=int(v["gate_supported"]>0 and v["ceiling_contradicted"]>0)
    return v


def screening(items):
    """No confirmation information enters a gate. All rows are held inputs."""
    def column(s):
        return [float(t[s]) for t in items]
    ratios=column("ratio0")
    measure=1/geometric_mean(ratios)
    total=sum(column("old_us0"))/sum(column("new_us0"))
    high=max(ratios)
    assert all(x>0 and isfinite(x) for x in (measure,total,high))
    x=max(items,key=lambda t:(float(t["ratio0"]),-int(t["index"])))
    return dict(mean0=measure,sum0=total,worst0=high,first=x["index"],none=1,
                mean=int(measure>=1.10),sum=int(total>=1.10),maximum=int(high<=LIMIT),
                mean_guard=int(measure>=1.10 and high<=LIMIT),sum_guard=int(total>=1.10 and high<=LIMIT),
                every=int(high<=PASS))


def identify(cards,entries):
    menus=by(entries,("url",))
    assert len(menus)==len(cards)
    for card in cards:
        tests=menus.pop((card["url"],))
        assert len(tests)==int(card["held"]) and all(t["frame"]==card["frame"] for t in tests)
        assert len(set(int(t["index"]) for t in tests))==len(tests)
        labels={k:card[k] for k in ("frame","identifier","pr","url","op","repository","held","speed0")}
        public=card["public_admitted"]==card["public_reported_pass"]=="1"
        assert not public or card["public_confirmed"]==card["confirmed"]
        item=dict(**labels,public=int(public),repeated=int(card["repeated"]),
                  harm=int(card["confirmed"]),joint=int(card["joint"]),**screening(tests))
        assert item["maximum"]==int(not int(card["alarms"]))
        row,=[x for x in tests if x["index"]==item["first"]]
        item["first_harm"]=int(row["confirmed"])
        if item["maximum"]==0:
            # Ties may take any one of several equal first-round scores in the original panel.
            assert item["worst0"]==float(card["alert_ratio0"])
        for r in (1,2):
            item["geo"+str(r)]=1/geometric_mean(q["ratio"+str(r)] for q in tests)
        yield item,tests
    assert not menus


def cuts(entries):
    """Scopes overlap. Re-enter the primary inventory once per scope."""
    groups={f:[] for f in FRAMES}
    groups.update(inventory=[],earlier=[],later=[],public=[],repeated=[])
    for t in entries:
        groups["inventory"].append(t)
        groups[t["frame"]].append(t)
        groups["later" if t["frame"] in LATE else "earlier"].append(t)
        for key in ("repeated","public"):
            if t[key]:
                groups[key].append(t)
    return groups


def reports(prs):
    """First summarize each method. The screening decisions are identical across methods."""
    for method in METHODS:
        sub=[t for t in prs if t["method"]==method]
        for scope,part in cuts(sub).items():
            if not part:
                continue
            if method=="both" and scope in ("inventory","repeated"):
                # No early A/A. The later group is the full target for this check.
                continue
            v=dict(scope=scope,method=method,prs=len(part),held=sum(int(t["held"]) for t in part))
            for col in CUTS:
                count=Counter(t[col] for t in part)
                for label in ("supported","contradicted","undecided"):
                    v[col+"_"+label]=count[label]
                    v["held_"+col+"_"+label]=sum(t[col+"_"+label] for t in part)
                assert sum(count.values())==len(part)
            for k in ("geo_supported","coexist","gain_and_loss"):
                v[k]=sum(t[k] for t in part)
            v["no_alarm"]=sum(t["maximum"] for t in part)
            v["measure_and_coexist"]=sum(t["mean"] and t["coexist"] for t in part)
            v["speed_and_harm"]=sum(t["ceiling"]=="contradicted" and t["mean"]
                                    and min(t["geo1"],t["geo2"])>=1.10 for t in part)
            yield v


def gates(prs):
    for scope,part in cuts([t for t in prs if t["method"]=="ordinary"]).items():
        assert part
        for rule in RULES:
            allow=[t for t in part if t[rule]]
            deny=[t for t in part if not t[rule]]
            assert len(allow)+len(deny)==len(part)
            out=dict(scope=scope,rule=rule,prs=len(part),held=sum(int(t["held"]) for t in part),
                     allowed=len(allow),rejected=len(deny),harm=sum(t["harm"] for t in part),
                     passed_loss=sum(t["harm"] for t in allow),denied_loss=sum(t["harm"] for t in deny),
                     passed_other=sum(1-t["harm"] for t in allow),denied_other=sum(1-t["harm"] for t in deny),
                     passed_joint=sum(t["joint"] for t in allow),
                     passed_without_alarm=sum(t["maximum"] for t in allow),
                     passed_visible=sum(t["harm"] and not t["maximum"] for t in allow),
                     passed_visible_same=sum(t["first_harm"] and not t["maximum"] for t in allow))
            assert out["passed_visible_same"]<=out["passed_visible"]<=out["passed_loss"]
            assert out["passed_loss"]+out["denied_loss"]==out["harm"]
            assert out["allowed"]==out["passed_loss"]+out["passed_other"]
            yield out


def main(root=RESULTS,dest=None):
    root=Path(root)
    dest=Path(dest or root/"tables")
    plan=planned(dest)
    assert (len(plan),FAMILY,RANK)==(PLANNED,12008,4)
    cards=[t for t in read(dest/"change_index.csv") if t["admitted"]=="1"]
    inputs=[t for t in read(dest/"workload_index.csv") if t["in_denominator"]=="1"]
    assert len(cards)==125 and len(inputs)==1533 and {row_key(t) for t in inputs}<=plan
    entries=list(base(inputs,root))
    prs=[]
    grid=[]
    for menu,items in identify(cards,entries):
        for method in METHODS:
            if method=="both" and menu["frame"] not in LATE:
                continue
            group=list(classify(items,method))
            grid.extend(group)
            v=dict(**menu,**profile(group,method))
            if method!="both":
                assert int(v["ceiling"]=="contradicted")==menu["harm" if method=="ordinary" else "joint"]
            prs.append(v)
    summary=list(reports(prs))
    decisions=list(gates(prs))
    assert len(prs)==125*2+39 and len(grid)==1533*2+39*16
    for k,out in (("cells",grid),("changes",prs),("summary",summary),("gates",decisions)):
        write_csv(dest/f"retention_{k}.csv",out)
        print(k,len(out))


if __name__=="__main__":
    main()
