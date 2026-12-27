"""Post-measurement decompositions. No reclassification of primary results.

Compare each step in two paths through the same operating points. This
is an explanation of the observations, not a new out-of-sample test.
"""
from argparse import ArgumentParser
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from .design import (CASES, WIDTH, SPLIT, ROUNDS, SCOPES, BLOCKS, ORDERS, BY_CASE, RESULTS,
                     spec, pairs, read, write)
from .records import TABLES, identity, files, raw, OVERLAP
from .effects import bounds, CHECKS
from .layout import unpack


def decomposition(k,scope,samples):
    """Each row is calculated within blocks, even when its parents have summaries."""
    def time(i,name):
        return np.array([samples[r,scope][f"{i}:{name}"] for r in ROUNDS])[:,None,:]

    metrics={}
    if k in WIDTH:
        # Endpoint gains are positive, as distinct from delta_us in effects.csv.
        # P4 is an intervening schedule. No uniqueness or independence of mediation.
        for t in spec(k):
            i=t["index"]
            w32,p4,w4=[time(i,a) for a in ["w32","p4","w4"]]
            narrow=w32-p4
            pack=p4-w4
            np.testing.assert_allclose(w32-w4,narrow+pack,atol=1e-9)
            metrics[i]={"narrow_us":narrow,"pack_us":pack,"total_us":w32-w4,"pack_minus_narrow_us":pack-narrow,
                        "narrow":p4/w32,"pack":w4/p4,"total":w4/w32}
        alternate=("narrow","pack","total")
    elif k in SPLIT:
        for t in spec(k):
            if t["panel"]!="main":
                continue
            i=t["index"]
            y1,y2,y8=[time(i,a) for a in ["y1","y2","y8"]]
            metrics[i]={"first_us":y1-y2,"further_us":y2-y8,"total_us":y1-y8,
                        "first":y2/y1,"further":y8/y2,"total":y8/y1}
        alternate=("first","further","total")
    else:
        return
    for i,d in metrics.items():
        np.testing.assert_allclose(d["total"],d[alternate[0]]*d[alternate[1]],atol=1e-12)
        for name,u in d.items():
            yield dict(**identity(k),scope=scope,key=i,type="setting",step=name,**bounds(u))
    for p in pairs(k):
        a,b=p["a"],p["b"]
        if a not in metrics:
            assert b not in metrics
            continue
        observed={}
        for name in alternate:
            observed[name]=metrics[b][name]/metrics[a][name]
            yield dict(**identity(k),scope=scope,key=p["pair"],type="interaction",step=name,
                       **bounds(observed[name]))
        np.testing.assert_allclose(observed[alternate[0]]*observed[alternate[1]],observed["total"],atol=1e-12)


def sense(rows):
    """Outcomes across strata. Each PR has unit weight and appears at most once per row."""
    for method,_ in ORDERS:
        for scope in SCOPES:
            for extra in (0,2):
                selected=[x for x in rows if x["scope"]==scope and x["method"]==method
                          and x["absolute"]==str(extra) and x["family"]!="L0"]
                for tag in dict.fromkeys(x["pair"] for x in selected):
                    panel=[x for x in selected if x["pair"]==tag]
                    pr=[x for x in panel if x["extra"]=="1"]
                    assert len({x["repo"] for x in panel})==len(panel)
                    groups={
                        "planned":panel,"extra":pr,
                        "fresh":[x for x in pr if x["fresh"]=="1"],
                        "without_sgl":[x for x in pr if x["case"]!="sgl"],
                        "L":[x for x in pr if x["family"]=="L"],
                        "G":[x for x in pr if x["family"]=="G"],
                        "L_fresh":[x for x in pr if x["family"]=="L" and x["fresh"]=="1"],
                        "G_fresh":[x for x in pr if x["family"]=="G" and x["fresh"]=="1"]}
                    if tag=="primary":
                        for x in pr:
                            groups["omit_"+x["case"]]=[q for q in pr if x!=q]
                        groups["disjoint_G"]=[q for q in pr if q["case"] in ("sgl","tona","foundry")]
                        groups["omit_two_stages"]=[q for q in pr if q["case"] not in ("tona","foundry")]
                        groups["fresh_omit_two_stages"]=[q for q in groups["omit_two_stages"] if q["fresh"]=="1"]
                        groups["no_dense_L"]=[q for q in pr if q["case"] in ("locus","scx")]
                        groups["unguarded"]=[q for q in pr if q["stratum"]=="packed"]
                        groups["guarded"]=[q for q in pr if q["stratum"]=="guarded"]
                    for criterion in ("component","native_direction","reversal","native_prediction","specificity"):
                        if not panel[0][criterion]:
                            continue
                        for g,v in groups.items():
                            if not v:
                                continue
                            count=Counter(q[criterion] for q in v)
                            assert set(count)<=set(CHECKS)
                            yield dict(pair=tag,scope=scope,method=method,absolute=extra,group=g,test=criterion,
                                       n=len(v),cases=" ".join(q["case"] for q in v),**{c:count[c] for c in CHECKS})


def compare_sources():
    for k in CASES:
        b=BY_CASE[k]
        row=OVERLAP.get(k,{})
        yield dict(**identity(k),op=b["op"],url=b["url"],parent=b["parent"],landing=b["landing"],
                   previous_frame=row.get("frame",""),prior_status=row.get("state",""),
                   role="negative" if k=="goai" else "retest" if row else "additional",
                   eligible_for_prediction=int(k!="goai" and not row),
                   consumer={
                      "ferrum":"last axis softmax","luminal":"dynamic extent sum",
                      "locus":"one Q8_0 dot product per row","scx":"CSR normalize only",
                      "ggml":"single nonoverlapping pool output per channel",
                      "goai":"expert top-1 normalization","flash":"one token of SiLU times a vector",
                      "sgl":"mHC post-mix","ort":"last axis ArgMax",
                      "tona":"state update only","foundry":"candidate rank stage only"}[k])


def more(base):
    extra=[]
    for k in (*WIDTH,*SPLIT):
        samples={(r,w["phase"]):w["samples"] for r in ROUNDS for w in files(raw(k,r,RESULTS/"raw"))
                 if w["kind"]=="time"}
        for scope in SCOPES:
            extra.extend(decomposition(k,scope,samples))
    table=read(base/"evidence.csv")
    main=read(base/"tails.csv")[0]
    ntails=int(main["tails"])+sum(row["tails"] for row in extra)
    prob=sum(comb(BLOCKS,i) for i in range(3))/2**BLOCKS
    assert ntails<200000
    write(base/"scope.csv",compare_sources())
    write(base/"launches.csv",launch_ledger(base,TABLES.parent/"build"))
    write(base/"placement.csv",placement())
    write(base/"steps.csv",extra)
    write(base/"transfer.csv",sense(table))
    write(base/"descriptive_tails.csv",[dict(registered=int(main["tails"]),supplement=ntails-int(main["tails"]),
                                             total=ntails,one_tail=prob,bound=ntails*prob)])
    print("Decompositions",len(extra),"total one-sided tails",ntails,"union bound",ntails*prob)


def launch_ledger(base,build):
    """One row per graph arm, joined to its executed binary and off-clock check."""
    objects={(v["case"],v["kernel"]):v for v in read(build/"sections.csv") if v["variant"]=="timer"}
    probes={(v["case"],v["index"],v["arm"],v["process"]):v for v in read(base/"probes.csv")}
    equivalences=set()
    for k in CASES:
        for r in (1,2):
            graph={}
            for v in files(raw(k,r,RESULTS/"raw")):
                if v["kind"]=="test" and v["phase"]=="capture":
                    node,=[z for z in v["nodes"] if z["kind"]==0]
                    graph[v["index"],v["arm"]]=node
            for (i,a),node in sorted(graph.items()):
                stat=probes.get((k,str(i),a,str(r)),{})
                section=objects[k,node["kernel"]]
                old=objects[k,graph[i,"old"]["kernel"]]
                same=int(section["code"]==old["code"] and
                         all(node[dim]==graph[i,"old"][dim] for dim in ["grid","block","shared"]))
                if a=="new" and i in (pairs(k)[0]["a"],pairs(k)[0]["b"]) and same:
                    equivalences.add((k,i))
                yield dict(**spec(k)[i],process=r,arm=a,entry=node["kernel"],timer_text=section["code"],same_parent=same,
                           grid_x=node["grid"][0],grid_y=node["grid"][1],block_x=node["block"][0],
                           block_y=node["block"][1],shared=node["shared"],
                           **{x:stat.get(x,"") for x in ("blocks","sms","hits","possible","total")},
                           **{x:section[x] for x in ("shuffle","atomic","fence","barrier")})
    assert equivalences=={(k,pairs(k)[0]["b"]) for k in ("scx","ggml")} | {
        (k,pairs(k)[0]["a"]) for k in ("sgl","flash","tona")}


def placement():
    """Observed useful blocks per SM over each untimed run, never concurrent occupancy."""
    for k in SPLIT:
        for r in (1,2):
            items=[v for v in files(raw(k,r,RESULTS/"raw")) if v["kind"]=="trace"]
            for v in sorted(items,key=lambda x:(x["index"],x["arm"])):
                ids,steps=np.split(unpack(v["raw"]),2)
                assert np.array_equal(steps>0,ids>0)
                hist=Counter(map(int,ids[steps>0]))
                assert len(hist)==v["sms"] and sum(hist.values())==v["blocks"]
                per_sm=Counter(hist.values())
                per_sm[0]=108-len(hist)
                yield dict(**spec(k)[v["index"]],process=r,arm=v["arm"],launched=len(ids),
                           useful=v["blocks"],sms=len(hist),max_per_sm=max(hist.values()),
                           counts_to_sm_frequency=" ".join(f"{n}={c}" for n,c in sorted(per_sm.items())))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=TABLES)
    more(ap.parse_args().out)
