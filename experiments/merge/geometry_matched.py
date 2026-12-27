"""Matched triples and index-only distribution contrasts for the two indexing changes."""
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

ROUTES={(72225,1):"axis0",(72225,0):"axis1",(72623,0):"nd"}
ATTRS="original original_harm2 new_harm new_gain ratio delta control at_risk rescue strict_rescue strict_at_risk harm gain new_losses traded improved worse grid block original_grid original_block".split()


def arm(q):
    return ROUTES[int(q["pr"]),int(q["mode"])]


def triples(data):
    for values,bag in sorted(by(data,("phase","t","k","inner","dist")).items()):
        phase,t,k,w,d=values
        assert len(bag)==3 and set(map(arm,bag))==set(ROUTES.values())
        assert len({(x["size"],x["vec"],x["fixed"]) for x in bag})==1
        row=dict(phase=phase,t=t,k=k,inner=w,dist=d,size=bag[0]["size"],vec=bag[0]["vec"],fixed=bag[0]["fixed"])
        for x in bag:
            tag=arm(x)
            row.update({tag+"_"+v:x[v] for v in ("index",*ATTRS)})
        for col in ("new_harm","new_gain","at_risk","rescue","harm","improved","worse","strict_at_risk","strict_rescue"):
            row[col]=sum(int(x[col]) for x in bag)
        yield row


def summary(rows):
    for (phase,),pool in sorted(by(rows,("phase",)).items()):
        for label,seq in [("all",pool)]+[(k+"="+v,g) for k in ("t","fixed","vec","dist")
                                         for (v,),g in sorted(by(pool,(k,)).items())]:
            flags=("new_harm","new_gain","at_risk","rescue","harm","improved","worse","strict_at_risk","strict_rescue")
            yield dict(phase=phase,subset=label,n=len(seq),
                       **{f"{k}_{j}":sum(x[k]==j for x in seq) for k in flags for j in range(4)})


def distributions(data,layouts,measurements):
    times={(x['pr'],x['index'],x['phase'],x['arm']):float(x['new_us']) for x in measurements}
    signatures={(q["pr"],q["index"],q["run"],q["arm"]):q for q in layouts}
    selected=[q for q in data if q["inner"] in ("7","8","31","32","128") and q["k"]=="4096"]
    for key,bag in sorted(by(selected,("phase","pr","mode","t","inner")).items()):
        phase,pr,mode,t,w=key
        by_dist={q["dist"]:q for q in bag}
        assert len(bag)==4 and set(by_dist)=={"iid","hot16","cycle","same"}
        for r in range(3):
            for name in ("old","new","grid","twin"):
                nodes=[signatures[pr,q["index"],str(r),name] for q in bag]
                assert len({n["ids"] for n in nodes})==4
                assert len({tuple(n[k] for k in ("grid","block","kernel","shared","x")) for n in nodes})==1
        iid=by_dist["iid"]
        for kind in ("hot16","cycle","same"):
            y=by_dist[kind]
            yield dict(phase=phase,pr=pr,mode=mode,t=t,inner=w,route=arm(iid),dist=kind,
                       original_index=iid["index"],changed_index=y["index"],
                       **{"iid_"+j:iid[j] for j in ATTRS},**{j:y[j] for j in ATTRS},
                       old_factor=float(y["old_us"])/float(iid["old_us"]),
                       grid_factor=float(y["new_us"])/float(iid["new_us"]),
                       twin_factor=times[pr,y["index"],phase,"twin"]/times[pr,iid["index"],phase,"twin"],
                       merged_factor=times[pr,y["index"],phase,"new"]/times[pr,iid["index"],phase,"new"],
                       reversal=int((int(iid["new_gain"]) and int(y["new_harm"])) or
                                    (int(iid["new_harm"]) and int(y["new_gain"]))))


def main(dest=ROOT):
    work=[t for t in read(dest/"geometry_effects.csv") if t["panel"]=="common" and t["policy"]=="grid"]
    rows=list(triples(work))
    pairs=list(distributions(work,read(dest/"geometry_layouts.csv"),read(dest/"geometry_cases.csv")))
    assert len(rows)==452 and len(pairs)==180
    for label,items in dict(triples=rows,matched=list(summary(rows)),frequencies=pairs).items():
        write_csv(dest/("geometry_"+label+".csv"),items)


if __name__=="__main__":
    main()
