"""Pair layouts across two independently implemented operators using measured offsets."""
from collections import Counter
from .bags_design import DRY as BAG_DRY
from .segments_design import DRY as SUM_DRY
from .build import RESULTS
from .design import read
from .stats import data,write_csv
from .graph_report import ROOT,by

PHASES=("write","repeat")
NAMES=("loss","gain","inside","open","unstable")


def offsets(root,kind):
    bags=kind=="bags"
    p=6835 if bags else 6998
    dry=BAG_DRY if bags else SUM_DRY
    records={}
    for r in (3,0,1,2):
        folder=dry if r==3 else root/kind
        for event in data(folder/f"{p}-{r}.jsonl.gz"):
            if event["kind"]=="inputs":
                for i,x in event["items"].items():
                    records[i,r]=tuple(x[k] for k in ("offsets","lengths","histogram","bags","used","empty","peak"))
    return records


def collect(root,dest):
    operator=offsets(root,"bags")
    reduce=offsets(root,"segments")
    menu={(t["index"],t["phase"]):t for t in read(dest/"bags_cells.csv")}
    edges={(t["source"],t["target"],t["phase"]):t for t in read(dest/"bags_pairs.csv")}
    common=[]
    match={}
    for v in read(dest/"segments_cells.csv"):
        s=v["phase"]
        if v["origin"]=="-1" or s not in PHASES or v["dtype"]!="i"+v["bits"]:
            continue
        i,j=v["origin"],v["index"]
        b=menu[i,s]
        assert b["pr"]=="6835" and v["segments"]==b["bags"] and v["values"]==b["used"]
        assert b["bits"]==v["bits"] and b["policy"]==v["policy"]
        assert match.setdefault(j,i)==i
        for r in range(4):
            assert operator[i,r]==reduce[j,r]
        t={k:b[k] for k in ("phase","policy","bits","length","bags","used","spacing","graph","orientation","shape","empty","peak")}
        t.update(bounds=i,reduction=j,family=v["family"],new=b["new"],y=v["y"])
        for r in range(4):
            t[f"offsets{r}"]=operator[i,r][0]
        for name,rec in (("bounds",b),("sum",v)):
            for k in ("label","joint_label","ratio","gap","plus2","joint_plus2"):
                t[name+"_"+k]=rec[k]
        common.append(t)
    assert len(match)==len(set(match.values()))==165 and len(common)==330
    pairs=[]
    for v in read(dest/"segments_pairs.csv"):
        i,j,s=v["source"],v["target"],v["phase"]
        if i not in match or s not in PHASES:
            continue
        assert j in match
        b=edges[match[i],match[j],s]
        assert v["category"]==("skew" if b["category"]=="length" else b["category"])
        z=menu[match[j],s]
        assert z["new"]==menu[match[i],s]["new"] and v["from_y"]==v["to_y"]=="1"
        t={k:z[k] for k in ("phase","policy","bits","length","bags","spacing","graph","orientation","shape","new")}
        t.update(category=v["category"],bounds_a=match[i],bounds_b=match[j],sum_a=i,sum_b=j)
        for name,rec in (("bounds",b),("sum",v)):
            for key,prefix in (("a","source"),("b","target"),("on","direct" if name=="bounds" else "new"),
                               ("int","interaction")):
                for field in ("label","joint_label","ratio","gap"):
                    t[f"{name}_{key}_{field}"]=rec[prefix+"_"+field]
            for k in ("gain_loss","loss_gain","joint_gain_loss","joint_loss_gain"):
                t[f"{name}_{k}"]=int(rec[k])
        pairs.append(t)
    assert Counter(t["category"] for t in pairs)=={"skew":126,"histogram":126,"order":24}
    return common,pairs


def summarize(group,a,b):
    u=Counter((x[a],x[b]) for x in group)
    assert all(x in NAMES and y in NAMES for x,y in u)
    tally=dict(n=len(group),both_loss=u["loss","loss"],both_gain=u["gain","gain"],
               opposite=u["loss","gain"]+u["gain","loss"],same_resolved=sum(u[k,k] for k in NAMES[:3]))
    for name,key in (("bounds",a),("sum",b)):
        for mark in NAMES:
            tally[name+"_"+mark]=sum(x[key]==mark for x in group)
    return tally,u


def tables(common,pairs):
    panels=[]
    repeated=[]
    for family,items,kinds in (("family",common,[""]),("category",pairs,["a_","b_","on_","int_"])):
        for (k,s),g in by(items,(family,"phase")).items():
            for prefix in ("","joint_"):
                for h in kinds:
                    field=h+prefix+"label"
                    info,ct=summarize(g,"bounds_"+field,"sum_"+field)
                    t=dict(sample=k,phase=s,joint=int(bool(prefix)),outcome=h[:-1] or "change",**info)
                    for x in NAMES:
                        for y in NAMES:
                            t[x+"_"+y]=ct[x,y]
                    panels.append(t)
                if family=="category":
                    z=dict(sample=k,phase=s,joint=int(bool(prefix)),n=len(g))
                    for name in ("gain_loss","loss_gain"):
                        for op in ("bounds","sum"):
                            z[op+"_"+name]=sum(x[op+"_"+prefix+name] for x in g)
                        z["both_"+name]=sum(x["bounds_"+prefix+name]*x["sum_"+prefix+name] for x in g)
                    repeated.append(z)
    return dict(inputs=common,pairs=pairs,summary=panels,switches=repeated)


def main(root=RESULTS,dest=ROOT):
    for name,items in tables(*collect(root,dest)).items():
        write_csv(dest/("sparse_transfer_"+name+".csv"),items)
        print(name,len(items))


if __name__=="__main__":
    main()
