"""Condition on the original endpoint choices. No input from these grids enters RQ1."""
from collections import defaultdict
from itertools import combinations, product
import json
from math import prod
from statistics import median

from .design import read
from .graph_report import by
from .later_grid_check import BASES, FAMILY, FRAME, K, collect
from .later_grid_plan import INPUT, RESULTS, delta, encoded, extract, plans
from .review_coordinates import normalized
from .stats import write_csv

CUT,SLOW=1/1.10,1.20
METHODS=("ordinary","joint")
MODES=("direct","graph")


def classify(lo,hi):
    assert 0<lo<=hi
    if lo>SLOW:
        return "loss"
    if hi<CUT:
        return "gain"
    if hi<=SLOW:
        return "within"
    return "open"


def assessment(t, checks, measurements, mode, method):
    p,i=t["pr"],t["index"]
    initial=dict(**t,mode=mode,primary=int(mode==t["phase"]),method=method)
    verifications=checks[p,i]
    assert sorted(z["run"] for z in verifications)==[0,1,2]
    rows=measurements.get((p,i,mode),[])
    if not all(z["valid"] for z in verifications):
        return dict(**initial,label="invalid"), {}
    if not rows:
        assert t["frame"]=="I" and mode=="graph"
        return dict(**initial,label="unavailable"), {}
    indexed={(z["run"],z["base"]):z for z in rows}
    assert len(rows)==len(indexed)==6
    assert set(indexed)==set(product(range(3),BASES))
    lower,upper=("lo","hi") if method=="ordinary" else ("low","high")
    keep={k:(r["ratio"],r[lower],r[upper]) for k,r in indexed.items()
          if method=="joint" or k[1]=="old"}
    a,b=min(z[1] for z in keep.values()),max(z[2] for z in keep.values())
    point={col:median(indexed[r,"old"][col] for r in range(3))
           for col in ("ratio","delta","old_us","new_us")}
    return dict(**initial,label=classify(a,b),lo=a,hi=b,**point,
                max_aa=max(abs(z["aa"]-1) for z in rows)),keep


def fold(xs,denoms):
    """Monotone product of bounds, always matching process and denominator."""
    assert xs and denoms
    if not all(xs+denoms):
        return {}
    assert all(set(u)==set(xs[0]) for u in xs+denoms)
    def at(k,i):
        return prod(g[k][i] for g in xs)/prod(g[k][3-i if i else 0] for g in denoms)
    lo=min(at(k,1) for k in xs[0])
    hi=max(at(k,2) for k in xs[0])
    ratio=median(at((r,"old"),0) for r in range(3))
    assert lo<=ratio<=hi
    return dict(ratio=ratio,lo=lo,hi=hi,sign=1 if lo>SLOW else -1 if hi<1/SLOW else 0)


def face(a,b,c,d):
    out={}
    for name,u,v in (("interaction",[d,a],[b,c]),("x0",[b],[a]),("x1",[d],[c]),
                     ("y0",[c],[a]),("y1",[d],[b])):
        res=fold(u,v)
        if not res:
            return dict(valid=0,interaction=0,opposed=0)
        out.update({name+"_"+k:x for k,x in res.items()})
    opposite=any(out[s+"0_sign"]*out[s+"1_sign"]==-1 for s in ("x","y"))
    assert not opposite or out["interaction_sign"]
    return dict(**out,valid=1,interaction=int(out["interaction_sign"]!=0),opposed=int(opposite))


def prior():
    rows=[r for r in read(INPUT) if int(r["index"])]
    result={}
    for (p,),cases in by(rows,("pr",)).items():
        pool=[g for g in cases if g["gain"]=="1"]
        for v in cases:
            if v["loss"]!="1":
                continue
            changes=[int(t["index"]) for t in pool if
                     normalized(json.loads(t["parameters"]),json.loads(v["parameters"]))["single"]]
            result[int(p),int(v["index"])]=changes
    return result


def known(z):
    return z["original"] not in (None,0)


def summarize_design(c, masks, group, bounds, original, edges, faces):
    p,loss=c["pr"],c["loss"]
    mode,method=group[masks[0]]["mode"],group[masks[0]]["method"]
    common=dict(frame=c["frame"],pr=p,mode=mode,method=method,primary=group[masks[0]]["primary"])
    axes=json.loads(c["dimensions"])
    n=len(axes)
    end=(1<<n)-1
    base,other=group[masks[0]],group[masks[end]]
    assert (base["original"],other["original"])==(loss,c["gain"])
    ok=base["label"]=="loss"
    good=other["label"]=="gain"
    hits,clear,links,novel=[],[],[],[]
    for k,(name,compound) in enumerate(axes):
        bit=1<<k
        for mask in sorted(masks):
            if (mask & bit) or (mask | bit) not in masks:
                continue
            left,right=masks[mask],masks[mask|bit]
            l,r=group[left],group[right]
            flip={l["label"],r["label"]}=={"gain","loss"}
            if not mask and not compound and ok:
                if r["label"]=="gain":
                    hits.append(name)
                    links.append(right)
                    if not known(r):
                        novel.append(name)
                if r["label"] in ("within","gain"):
                    clear.append(name)
            key=(p,min(left,right),max(left,right))
            if key not in edges:
                args=[json.loads(z["parameters"]) for z in (l,r)]
                assert bool(normalized(*args)["single"])!=compound
                assert [q for q,_ in delta(*args)]==sorted(name.split("+"))
                info=fold([bounds[right]],[bounds[left]])
                row=dict(**common,a=left,b=right,coordinate=name,scalar=int(not compound),
                         measured=int(bool(info)),old_menu=int(known(l) and known(r)),
                         original_a=l["original"],original_b=r["original"],
                         label_a=l["label"],label_b=r["label"],reversal=int(flip),
                         designs=[],replicated=0,**info)
                for z,col in ((l,"a"),(r,"b")):
                    for field in ("old_us","new_us","ratio","lo","hi"):
                        row[col+"_"+field]=z.get(field)
                edges[key]=row
            entry=edges[key]
            assert entry["coordinate"]==name and entry["reversal"]==int(flip)
            entry["designs"].append(loss)
            entry["replicated"]|=int(ok and good)
    for x,y in combinations([i for i,(_,v) in enumerate(axes) if not v],2):
        for m in sorted(masks):
            if m & ((1<<x)|(1<<y)):
                continue
            square=(m,m|(1<<x),m|(1<<y),m|(1<<x)|(1<<y))
            if not all(mask in masks for mask in square):
                continue
            ids=[masks[j] for j in square]
            key=(p,*sorted(ids))
            if key not in faces:
                stat=face(*(bounds[j] for j in ids))
                faces[key]=dict(**common,axis_x=axes[x][0],axis_y=axes[y][0],
                                a=ids[0],b=ids[1],c=ids[2],d=ids[3],designs=[],replicated=0,**stat)
            f=faces[key]
            assert (f["axis_x"],f["axis_y"])==(axes[x][0],axes[y][0])
            f["designs"].append(loss)
            f["replicated"]|=int(ok and good)
    return dict(**common,loss=loss,gain=c["gain"],loss_cell=base["index"],gain_cell=other["index"],
                left=base["label"],right=other["label"],rep_loss=int(ok),rep_gain=int(good),
                pair=int(ok and good),original_gain=int(bool(original)),original_indices=encoded(original),
                one_gain=int(bool(hits)),one_clear=int(bool(clear)),new_gain=int(bool(novel)),
                requires_new=int(bool(novel) and len(novel)==len(hits)),
                axes=encoded(hits),neighbors=encoded(links),extra_axes=encoded(novel),
                clear_axes=encoded(clear),loss_ratio=base.get("ratio"),gain_ratio=other.get("ratio"))


def full(cells,checks,runs,original):
    designs,member,_=plans()
    groups=by(member,("pr","loss"))
    flags=by(checks,("pr","index"))
    raw=by(runs,("pr","index","mode"))
    empty=dict(cells=[],replication=[],edges=[],faces=[])
    for mode,method in product(MODES,METHODS):
        table=defaultdict(dict)
        bounds=defaultdict(dict)
        for item in cells:
            p,i=item["pr"],item["index"]
            row,vals=assessment(item,flags,raw,mode,method)
            table[p][i]=row
            bounds[p][i]=vals
            empty["cells"].append(row)
        edges,faces={},{}
        for c in designs:
            key=c["pr"],c["loss"]
            masks={v["mask"]:v["index"] for v in groups[key] if not v["excluded"]}
            assert len(masks)==c["valid"]
            rec=summarize_design(c,masks,table[key[0]],bounds[key[0]],original[key],edges,faces)
            empty["replication"].append(rec)
        for kind,d in (("edges",edges),("faces",faces)):
            for item in d.values():
                assert len(item["designs"])==len(set(item["designs"]))
                item["designs"]=encoded(item["designs"])
                empty[kind].append(item)
    return empty


def table(results):
    for view,method in product(("primary",*MODES),METHODS):
        def group(name):
            return [x for x in results[name] if x["method"]==method and
                    (x["primary"] if view=="primary" else x["mode"]==view)]
        for p in (0,*FRAME):
            keep=lambda a:[v for v in group(a) if not p or v["pr"]==p]
            matches,all_edges,faces,cells=map(keep,("replication","edges","faces","cells"))
            summary=dict(view=view,method=method,pr=p or "all",prs=len({r["pr"] for r in matches}),
                         losses=len(matches),cells=len(cells))
            def count(k,items):
                summary[k]=len(items)
                summary[k+"_prs"]=len({r["pr"] for r in items})
            for tag in ("invalid","unavailable","gain","loss","within","open"):
                count("cells_"+tag,[v for v in cells if v["label"]==tag])
            for attr in ("rep_loss","rep_gain","pair","original_gain","one_gain","one_clear","new_gain","requires_new"):
                count(attr,[t for t in matches if t[attr]])
            count("paired_gain",[t for t in matches if t["one_gain"] and t["pair"]])
            count("additional",[t for t in matches if t["one_gain"] and not t["original_gain"]])
            scalar=[v for v in all_edges if v["scalar"] and v["measured"]]
            flips=[v for v in scalar if v["reversal"]]
            count("edges",scalar)
            count("compound",[v for v in all_edges if not v["scalar"] and v["measured"]])
            count("flips",flips)
            count("fresh",[v for v in flips if not v["old_menu"]])
            count("paired_flip",[v for v in flips if v["replicated"]])
            for field in ("valid","interaction","opposed"):
                count("face_"+field,[v for v in faces if v[field]])
            yield summary


def main(root=RESULTS):
    dest=root/"tables"
    assert extract(dest)==read(INPUT)
    original=prior()
    assert len(original)==22 and len({p for (p,i),g in original.items() if g})==5
    design,membership,cells=plans()
    assert len(cells)==82 and FAMILY==1968 and K==5
    checks,times=[],[]
    for p,r in product(FRAME,range(3)):
        v,t=collect(root/"later_grid",p,r,root=root)
        checks.extend(v)
        times.extend(t)
    assert len(checks)==len(cells)*3
    data=full(cells,checks,times,original)
    data.update(summary=list(table(data)),checks=checks,runs=times,design=design,membership=membership)
    for k,rows in data.items():
        write_csv(dest/f"later_grid_{k}.csv",rows)
        print(k,len(rows))


if __name__=="__main__":
    main()
