"""Fixed-list count distributions and transfer of earlier first-alarm rules."""
from collections import Counter
from math import isclose

from .budget_replay import (COUNTS,DUPLICATE,FIXED,LATER,LEGACY,MODES,POLICIES,ROOT,VALUES,
                            by,earlier,later)
from .opportunities import pdf
from .stats import write_csv


def central(mass,q):
    total=0.
    for k,n in enumerate(mass):
        total+=n
        if total>=q:
            return k
    raise ValueError("Invalid count probabilities")


def select(rows,prefer="A"):
    keep=[q for q in rows if q["url"]!=DUPLICATE or q["frame"]==prefer]
    assert all(v["url"]!=DUPLICATE for v in keep) or prefer in ("A","E")
    return keep


def plans(records):
    basic=[v for v in records if v["frame"] in LEGACY]
    late=[v for v in records if v["frame"] in LATER and v["mode"]==MODES[v["frame"]]]
    direct=[v for v in records if v["frame"] in LATER and v["mode"]=="direct"]
    for name in LEGACY+LATER:
        yield name,[v for v in basic+late if v["frame"]==name]
    yield "early",select(basic)
    yield "early_git",select(basic,"E")
    yield "early_remove",select(basic,None)
    yield "later",late
    yield "later_repeated",[v for v in late if v["repeated"]]
    yield "later_public",[v for v in late if v["public"]]
    yield "later_panel",[v for v in late if v["public"] and v["panel"]]
    yield "later_other",[v for v in late if not v["public"]]
    yield "later_direct",direct
    for drop in LATER:
        yield "later_without_"+drop,[v for v in late if v["frame"]!=drop]
    yield "joint",select(basic)+late


def totals(rows):
    assert len({x["url"] for x in rows})==len(rows)
    z=dict(n=len(rows),harm=sum(x["harm"] for x in rows),
           cases_available=sum(x["n"] for x in rows),labels=sum(x["losses"] for x in rows))
    z.update({k:sum(x[k] for x in rows) for k in VALUES})
    assert isclose(z["located"]+z["not_selected"]+z["not_screened"]+z["stopped"],z["harm"])
    assert isclose(z["hit"]+z["miss"],z["harm"])
    assert isclose(z["alarm"],z["false"]+z["hit"])
    return z


def estimate(rows,label):
    cells=by(rows,("policy","budget"))
    for k in COUNTS:
        uniform=cells["uniform",k]
        dist=pdf([q["located"] for q in uniform if q["harm"]])
        mean=sum(q["located"] for q in uniform)
        assert isclose(mean,sum(j*v for j,v in enumerate(dist)))
        for p in POLICIES:
            g=cells[p,k]
            assert {x["url"] for x in g}=={x["url"] for x in uniform}
            t=totals(g)
            if p!="uniform":
                assert t["located"]==int(t["located"])
                tail=min(1.,sum(dist[int(t["located"]):]))
            else:
                tail=None
            adjust=(min(1.,len(FIXED)*len(COUNTS)*tail) if label=="later" and p!="uniform" else None)
            yield dict(subset=label,budget=k,policy=p,**t,uniform=mean,over_random=t["located"]-mean,
                       lo_count=central(dist,.025),hi_count=central(dist,.975),tail=tail,adjusted=adjust)


def priority(records,k):
    candidates=[z for z in estimate(records,"given") if z["budget"]==k]
    assert len(candidates)==len(POLICIES)
    return min(candidates,key=lambda v:(-round(v["located"],12),round(v["unconfirmed"],12),
                                     round(v["cases"],12),v["seconds"],POLICIES.index(v["policy"])))


def transfer(rows):
    early=[v for v in rows if v["frame"] in LEGACY]
    later=[v for v in rows if v["frame"] in LATER]
    splits=[("later","IJK",early,later)]
    for f in LATER:
        splits.append(("individual",f,early,[v for v in later if v["frame"]==f]))
    for repo in sorted({q["repository"] for q in rows}):
        splits.append(("outside",repo,[v for v in rows if v["repository"]!=repo],
                      [v for v in rows if v["repository"]==repo]))
    for role,name,source,target in splits:
        assert {q["repository"] for q in source}.isdisjoint({q["repository"] for q in target})
        for k in COUNTS:
            chosen=priority(source,k)
            t=[q for q in target if q["budget"]==k]
            selected=[q for q in t if q["policy"]==chosen["policy"]]
            random=[q for q in t if q["policy"]=="uniform"]
            reference=totals(random)
            out=totals(selected)
            yield dict(split=role,target=name,budget=k,policy=chosen["policy"],source_n=chosen["n"],
                       source_harm=chosen["harm"],source_located=chosen["located"],
                       source_random=chosen["uniform"],**out,
                       random=reference["located"],difference=out["located"]-reference["located"],
                       extra_unconfirmed=out["unconfirmed"]-reference["unconfirmed"],
                       extra_seconds=out["seconds"]-reference["seconds"])


def outside(rows):
    for k in COUNTS:
        data=[x for x in rows if x["split"]=="outside" and x["budget"]==k]
        v=Counter(x["policy"] for x in data)
        yield dict(budget=k,projects=len(data),positive_projects=sum(q["harm"]>0 for q in data),
                   **{p:v[p] for p in POLICIES},
                   **{t:sum(q[t] for q in data) for t in ("n","harm","random","difference",
                        "extra_unconfirmed","extra_seconds",*VALUES)})


def main(dest=ROOT):
    subjects,records=[],[]
    sources=[earlier(dest),later("I","direct",dest),later("J","graph",dest),later("K","graph",dest),
             later("J","direct",dest),later("K","direct",dest)]
    for collection in sources:
        for q,rows in collection:
            subjects.append(q)
            records.extend(rows)
    original=[z for z in subjects if z["frame"] in LEGACY or z["mode"]==MODES[z["frame"]]]
    assert len(original)==160 and len({q["url"] for q in original})==159
    assert {k:n for k,n in Counter(q["url"] for q in original).items() if n>1}=={DUPLICATE:2}
    tables=list(plans(records))
    summaries=[q for name,part in tables for q in estimate(part,name)]
    master=dict(tables)["joint"]
    out=list(transfer(master))
    result=dict(subjects=subjects,replayed=records,results=summaries,transfer=out,outside=list(outside(out)))
    for attr,v in result.items():
        write_csv(dest/f"budget_{attr}.csv",v)
        print(attr,len(v))
    print("primary",len(original),"unique",len({q["url"] for q in original}))


if __name__=="__main__":
    main()
