"""Conditional workload contrasts within the complete scalar grids of CROSS.md."""
from collections import defaultdict
from itertools import combinations, product
import json
from statistics import median

from .analyze import DEFAULT
from .cross_design import GRID, flatten
from .design import read
from .stats import write_csv

ORDER=((0,0),(1,0),(0,1),(1,1))
CUT=1.20


def divide(rows, numerator, denominator):
    """Enclose a positive product ratio, separately in each of three processes."""
    values=[]
    for j in range(3):
        def term(keys,measure):
            x=1.0
            for key in keys:
                x*=float(rows[key][measure+str(j)])
            return x
        lo=term(numerator,"low")/term(denominator,"high")
        hi=term(numerator,"high")/term(denominator,"low")
        point=term(numerator,"ratio")/term(denominator,"ratio")
        assert 0<lo<=point<=hi
        values.append((lo,point,hi))
    low=min(x[0] for x in values)
    high=max(x[-1] for x in values)
    sign=int(low>CUT)-int(high<1/CUT)
    return dict(estimate=median(x[1] for x in values),lo=low,hi=high,direction=sign)


def difference(rows):
    assert set(rows)==set(ORDER)
    if not all(int(x["valid"]) for x in rows.values()):
        return dict(valid=0)
    values={"interaction":divide(rows,[(0,0),(1,1)],[(1,0),(0,1)])}
    for i in (0,1):
        values["x"+str(i)]=divide(rows,[(1,i)],[(0,i)])
        values["y"+str(i)]=divide(rows,[(i,1)],[(i,0)])
    def reverse(k):
        return values[k+"0"]["direction"]*values[k+"1"]["direction"]==-1
    found=values["interaction"]["direction"]!=0
    assert found or not (reverse("x") or reverse("y"))
    return dict(valid=1,departure=int(found),opposite_x=int(reverse("x")),opposite_y=int(reverse("y")),
                opposite=int(reverse("x") or reverse("y")),
                **{k+"_"+v:res for k,r in values.items() for v,res in r.items()})


def collapse(edges,cells):
    seen={}
    for e in edges:
        study=e["dataset"]
        p,q=sorted((int(e["a"]),int(e["b"])))
        a,b=(cells[study,k] for k in (p,q))
        key=(study,p,q)
        record=dict(dataset=study,study=e["study"],pr=e["pr"],field=e["field"],scalar=int(e["scalar"]),
                    a=p,b=q,a_original=a["original"],b_original=b["original"],
                    added=int(not a["original"])+int(not b["original"]),valid=int(int(a["valid"]) and int(b["valid"])),
                    invert=int(e["invert"]),strict=int(e["strict"]),a_status=a["adjusted"],b_status=b["adjusted"])
        assert record["strict"]==int({record["a_status"],record["b_status"]}=={"loss","gain"})
        if key in seen:
            assert seen[key][0]==record
        else:
            seen[key]=(record,[])
        seen[key][1].append(e["loss"])
    return [dict(**a,losses=" ".join(names)) for a,names in seen.values()]


def squares(design,cells):
    groups=defaultdict(list)
    for d in design:
        if not d["exclusion"]:
            groups[d["dataset"],d["loss"]].append(d)
    seen={}
    for (study,loss),group in groups.items():
        factors=group[0]["factors"].split()
        idx={d["mask"]:int(d["index"]) for d in group}
        assert len(idx)==len(group)
        for x,y in combinations(range(len(factors)),2):
            a,b=factors[x],factors[y]
            if "kv_vector" in (a,b):
                continue
            for bits in (m for m in idx if m[x]==m[y]=="0"):
                indices=[]
                for i,j in ORDER:
                    m=list(bits)
                    m[x],m[y]=str(i),str(j)
                    indices.append(idx.get("".join(m)))
                if None in indices:
                    continue
                key=study,tuple(sorted(indices))
                if key in seen:
                    prev,losses=seen[key]
                    assert (prev["x"],prev["y"])==(a,b)
                    losses.append(loss)
                    continue
                raw={k:flatten(json.loads(cells[study,k]["params"])) for k in indices}
                levels=lambda field:sorted({p[field] for p in raw.values()})
                u,v=levels(a),levels(b)
                assert len(u)==len(v)==2
                for name in raw[indices[0]]:
                    if name not in (a,b):
                        assert all(p[name]==raw[indices[0]][name] for p in raw.values())
                rows={(u.index(p[a]),v.index(p[b])):cells[study,k] for k,p in raw.items()}
                row=dict(dataset=study,pr=group[0]["pr"],study=group[0]["study"],x=a,y=b,
                         x0=u[0],x1=u[1],y0=v[0],y1=v[1],added=sum(not t["original"] for t in rows.values()))
                for i,j in ORDER:
                    r=rows[i,j]
                    row[f"cell{i}{j}"]=r["index"]
                    row[f"ratio{i}{j}"]=r.get("ratio","")
                    row[f"class{i}{j}"]=r["adjusted"]
                seen[key]=({**row,**difference(rows)},[loss])
    return [dict(**r,losses=" ".join(names)) for r,names in seen.values()]


def by_change(cells,edges,faces):
    for d in sorted({k for k,_ in cells}):
        group=[c for (s,i),c in cells.items() if s==d]
        e=[x for x in edges if x["dataset"]==d and x["scalar"] and x["valid"]]
        f=[x for x in faces if x["dataset"]==d and x["valid"]]
        sig=[x for x in e if x["strict"]]
        yield dict(dataset=d,pr=group[0]["pr"],study=group[0]["study"],cells=len(group),
                   novel=sum(not x["original"] for x in group),scalar=len(e),flips=len(sig),
                   both_original=sum(x["added"]==0 for x in sig),
                   one_novel=sum(x["added"]==1 for x in sig),
                   both_novel=sum(x["added"]==2 for x in sig),faces=len(f),
                   interactions=sum(x["departure"] for x in f),opposite=sum(x["opposite"] for x in f),
                   new_faces=sum(x["added"]==4 for x in f),
                   new_interactions=sum(x["added"]==4 and x["departure"] for x in f))


def main(dest=DEFAULT):
    cells={(t["dataset"],int(t["index"])):t for t in read(dest/"cross_cells.csv")}
    assert len(cells)==130
    edges=collapse(read(dest/"cross_edges.csv"),cells)
    faces=squares(read(GRID),cells)
    pairs={(r["dataset"],r["a"],r["b"]) for r in edges if r["scalar"]}
    for row in faces:
        ids=[int(row[f"cell{i}{j}"]) for i,j in ORDER]
        for m,n in ((0,1),(0,2),(1,3),(2,3)):
            assert (row["dataset"],*sorted((ids[m],ids[n]))) in pairs
    summary=list(by_change(cells,edges,faces))
    assert len(summary)==10 and sum(r["novel"] for r in summary)==93
    for k,r in [("unique",edges),("squares",faces),("effects",summary)]:
        write_csv(dest/f"cross_{k}.csv",r)
        print(k,len(r))


if __name__=="__main__":
    main()
