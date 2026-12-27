"""Within-block operator, intervention and module effects for FBGEMM."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from statistics import mean,median

from .bags_design import (DRY,EXAMPLES,PHASES,PRS,arms,phases,verify)
from .bags_suite import checked
from .build import RESULTS
from .design import read
from .graph_report import ROOT
from .light_decisions import enough
from .stats import lower_rank,write_csv

STATUS=("gain","inside","open","loss","unstable")
BOUND=150000
assert lower_rank(31,BOUND)==3
SINGLE={"change":[("old","new"),("aa","new")],"option":[("off","new")],
        "retained":[("old","off"),("aa","off")],"force":[("off","thread")]}
DIRECT={"parent":["old","aa"],"new":["new"],"off":["off"],"thread":["thread"]}


def include(group,s):
    return [k for k in group if s in PHASES[:2] or k not in ("thread","force")]


def compare(a,b,c=None,d=None):
    # Ratio of ratios = (d/c)/(b/a) and matched difference in differences.
    if c is None:
        assert d is None
        ratios=sorted(Q(y,x) for x,y in zip(a,b,strict=True))
        gaps=sorted(Q(y-x,1000000) for x,y in zip(a,b,strict=True))
        base,alt=median(a)/1e6,median(b)/1e6
    else:
        ratios=sorted(Q(w*x,y*z) for x,y,z,w in zip(a,b,c,d,strict=True))
        gaps=sorted(Q((w-z)-(y-x),1000000) for x,y,z,w in zip(a,b,c,d,strict=True))
        base=median(Q(y,x) for x,y in zip(a,b,strict=True))
        alt=median(Q(y,x) for x,y in zip(c,d,strict=True))
    assert len(ratios)==31
    v=dict(ratio=ratios[15],gap=gaps[15],before=base,after=alt)
    for label,k in (("",11),("joint_",3)):
        for key,x in (("",ratios),("d",gaps)):
            v[label+key+"lo"],v[label+key+"hi"]=x[k-1],x[-k]
    return v


def stable(x,s):
    a=compare(x["old"],x["aa"])
    if s in PHASES[:2]:
        return Q(20,21)<=a["ratio"]<=Q(21,20) or abs(a["gap"])<2
    return Q(99,100)<a["ratio"]<Q(101,100)


def limits(s):
    if s in PHASES[:2]:
        return Q(10,11),Q(11,10),Q(6,5)
    return Q(99,100),Q(101,100),Q(101,100)


def summarize(byrun,good,s):
    assert len(byrun)==len(good)==3
    gain,inside,loss=limits(s)
    # A duplicate is a second baseline within each process, never an extra trial.
    z=dict(stable=int(all(good[1:])),alarm=int(byrun[0][0]["ratio"]>loss))
    keep=byrun[1]+byrun[2]
    for i,v in enumerate(byrun):
        z[f"ratio{i}"]=mean(x["ratio"] for x in v)
        z[f"gap{i}"]=mean(x["gap"] for x in v)
    for k in ("before","after","ratio","gap"):
        z[k]=mean(x[k] for x in keep)
    for tag in ("","joint_"):
        for end,op in (("lo",min),("hi",max)):
            for kind in ("","d"):
                name=tag+kind+end
                z[name]=op(x[name] for x in keep)
        a,b=z[tag+"lo"],z[tag+"hi"]
        status=("unstable" if not z["stable"] else "gain" if b<gain else "loss" if a>loss else
                "inside" if a>gain and b<inside else "open")
        z[tag+"label"]=status
        z[tag+"plus2"]=int(status=="loss" and z[tag+"dlo"]>2)
    return z


def estimate(cache,tests,source,s,target=None):
    x=[cache[source,s,r] for r in range(3)]
    y=[cache[target,s,r] for r in range(3)] if target is not None else [None]*3
    st=[stable(v,s) and (w is None or stable(w,s)) for v,w in zip(x,y,strict=True)]
    for name in include(tests,s):
        work=[]
        for v,w in zip(x,y,strict=True):
            row=[]
            for item in tests[name]:
                if tests is DIRECT:
                    row.append(compare(v[item],w[item]))
                elif target is None:
                    row.append(compare(v[item[0]],v[item[1]]))
                else:
                    row.append(compare(v[item[0]],v[item[1]],w[item[0]],w[item[1]]))
            work.append(row)
        yield dict(test=name,**summarize(work,st,s))


def observations(root):
    records=[]
    cache={}
    info={}
    for p in PRS:
        for r in (3,0,1,2):
            groups,failures=checked(DRY if r==3 else root/"bags",p,r,root)
            assert not failures,(p,r,failures)
            for log in groups:
                g=log[0]["cases"]
                tm={x["phase"]:x for x in log if x["kind"]=="time"}
                probes=sum(len(x["probes"]) for x in log if x["kind"]=="negative")
                records.append(dict(pr=p,run=r,group=g[0]["group"],pos=log[0]["pos"],valid=int(log[-1]["valid"]),
                                    cases=len(g),graphs=len(log[2]["graphs"]),probes=probes,
                                    validations=sum(len(x["seen"]) for x in log if x["kind"]=="check"),
                                    samples=sum(31*len(x["samples"]) for x in tm.values()),
                                    seconds=log[-1]["seconds"],timing_s=sum(x["wall_s"] for x in tm.values())))
                for t in g:
                    i=t["index"]
                    info[i,r]=log[1]["items"][str(i)]
                    if r!=3:
                        for s in phases(t):
                            cache[i,s,r]={a:enough(tm[s]["samples"][f"{i}:{a}"]) for a in arms(s)}
    return records,cache,info


def rollups(menu):
    groups=defaultdict(list)
    for x in menu:
        group=x["category"] if x["category"]!="unused" else "unused"+str(x["switch"])
        for p in (x["pr"],"all"):
            groups[p,group,x["phase"]].append(x)
    for (p,kind,s),items in groups.items():
        result=dict(pr=p,category=kind,phase=s,n=len(items))
        for tag in ("","joint_"):
            for k in ("from_loss","to_loss","from_gain","to_gain","gain_loss","loss_gain","both_loss",
                      "direct_loss","direct_gain","interaction_loss","interaction_gain","fixed","resolved"):
                result[tag+k]=sum(t[tag+k] for t in items)
        yield result


def turn(a,b):
    return dict(from_loss=int(a=="loss"),to_loss=int(b=="loss"),from_gain=int(a=="gain"),to_gain=int(b=="gain"),
                gain_loss=int((a,b)==("gain","loss")),loss_gain=int((a,b)==("loss","gain")),
                both_loss=int(a==b=="loss"))


def combine(edge,s,left,right,direct,inter):
    q=dict(**edge,phase=s)
    for name,v in (("source",left),("target",right),("direct",direct["new"]),
                   ("interaction",inter["change"]),*( (name,direct[name]) for name in direct if name!="new")):
        for k in ("ratio","gap","label","joint_label","plus2","joint_plus2"):
            q[name+"_"+k]=v[k]
    for tag in ("","joint_"):
        k=tag+"label"
        values=turn(left[k],right[k])
        fixed=int(all(direct[a][k]=="inside" for a in ("off","thread"))) if s in PHASES[:2] else ""
        values.update(direct_loss=int(direct["new"][k]=="loss"),direct_gain=int(direct["new"][k]=="gain"),
                      interaction_loss=int(inter["change"][k]=="loss"),interaction_gain=int(inter["change"][k]=="gain"),
                      fixed=fixed,resolved=int(bool(fixed) and direct["new"][k] in ("gain","loss")))
        for field,value in values.items():
            # Avoid ambiguity between a model panel without forcing and a failed control.
            if field=="fixed" and value=="":
                value=0
            q[tag+field]=value
    q["has_fixed"]=int(s in PHASES[:2])
    return q


def tables(root=RESULTS):
    records,cache,meta=observations(root)
    grid,edges=verify()
    assert len(records)==504 and len(meta)==438*4 and len(cache)==968*3
    assert sum(t["samples"] for t in records)==4748*3*31
    settings=[]
    all_effects=[]
    comparisons=[]
    edgeset=[]
    per={}
    for t in grid:
        i=t["index"]
        a=meta[i,1]
        if not t["graph"]:
            assert len({meta[i,r]["flat"] for r in range(4)})==4
        for s in phases(t):
            stats=list(estimate(cache,SINGLE,i,s))
            all_effects.extend(dict(pr=t["pr"],index=i,phase=s,**u) for u in stats)
            q={t["test"]:t for t in stats}
            c=dict(**t,phase=s,valid=1,empty=a["empty"],peak=a["peak"],active1=a["active"],active2=meta[i,2]["active"],
                   maxima1=a["maxima"],maxima2=meta[i,2]["maxima"])
            for r in range(3):
                ctrl=compare(cache[i,s,r]["old"],cache[i,s,r]["aa"])
                c[f"aa{r}"],c[f"aagap{r}"]=ctrl["ratio"],ctrl["gap"]
            for name,v in q.items():
                for k,z in v.items():
                    if k=="test":
                        continue
                    if name=="change":
                        c[k]=z
                    elif k in ("ratio","gap","label","joint_label","plus2"):
                        c[name+"_"+k]=z
            per[i,s]=c
            settings.append(c)
    for e in edges:
        i,j=e["source"],e["target"]
        a,b=grid[i],grid[j]
        assert (a["new"]!=b["new"])==e["switch"]
        for s in phases(e):
            views={}
            for name,tests in (("direct",DIRECT),("interaction",SINGLE)):
                group=list(estimate(cache,tests,i,s,j))
                comparisons.extend(dict(**e,phase=s,kind=name,**t) for t in group)
                views[name]={t["test"]:t for t in group}
            edgeset.append(combine(e,s,per[i,s],per[j,s],views["direct"],views["interaction"]))
    assert len(settings)==968 and len(edgeset)==600
    origins=[]
    for t in read(EXAMPLES):
        one,=[u for u in grid if u["origin"] and all(str(u[k])==t[k] for k in ("pr","batch","tables","length","entries"))]
        for s in PHASES[:2]:
            u=per[one["index"],s]
            origins.append(dict(**t,index=one["index"],phase=s,reported_ratio=float(t["gate_on_us"])/float(t["gate_off_us"]),
                                ratio=u["ratio"],label=u["label"],option_ratio=u["option_ratio"],option_label=u["option_label"]))
    assert len(origins)==42
    return dict(records=records,cells=settings,effects=all_effects,contrasts=comparisons,
                pairs=edgeset,summary=list(rollups(edgeset)),public=origins)


def main(root=RESULTS,dest=ROOT):
    z=tables(root)
    for key,table in z.items():
        write_csv(dest/("bags_"+key+".csv"),[{k:float(v) if isinstance(v,Q) else v for k,v in t.items()} for t in table])
    for s in PHASES:
        g=[t for t in z["cells"] if t["phase"]==s]
        print("bags",s,len(g),Counter(t["label"] for t in g),"joint",Counter(t["joint_label"] for t in g))


if __name__=="__main__":
    main()
