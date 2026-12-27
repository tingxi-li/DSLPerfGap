"""Make the ordered deployment experiment available to the offline viewer."""
import csv
from collections import defaultdict

KEYS="model size batch".split()
NUMBERS="pct lo hi screen process1 process2 delta_us max_drift base_us".split()
FORECAST="curve_lo curve_hi add_pct first_pct old0".split()
MODES=("graph","eager")
ORIGINS=("git","release")
BLOCKS=("first","rest","all","interaction")
EXPECTED={"resnet":53,"bit":49,"unet":51}
TAGS={"gain","loss","bounded","unresolved","unstable","invalid"}


def rows(folder,name):
    with (folder/f"gn_prefix_{name}.csv").open() as f:
        for r in csv.DictReader(f):
            yield tuple(r[a] for a in KEYS),r


def common(r):
    tag=r["classification"]
    assert tag in TAGS and r["at2"] in TAGS
    return dict(classification=tag,at2=r["at2"],valid=int(r["valid"]),stable=int(r["stable"]),
                **{s:float(r[s]) for s in NUMBERS})


def load_prefix(names,folder):
    if not (folder/"gn_prefix_curves.csv").is_file():
        return []
    curves=defaultdict(list)
    extra=defaultdict(dict)
    panels=defaultdict(set)
    for key,r in rows(folder,"pairs"):
        if (r["phase"],r["source"])==("graph","git"):
            panels[key,r["effect"]].add(int(r["panel"]))
    for key,r in rows(folder,"curves"):
        group,=panels[key,r["effect"]]
        assert group in (0,1,2) if key[0]=="resnet" and key[-1]=="16" else group==0
        assert r["phase"]=="graph" and r["source"]=="git" and r["curve"] in TAGS
        curves[key].append(dict(**common(r),prefix=int(r["prefix"]),site=r["site"],width=int(r["width"]),
                                curve=r["curve"],panel=group,usable=int(r["usable"]),**{s:float(r[s]) for s in FORECAST}))
    for key,r in rows(folder,"estimates"):
        if r["effect"] in BLOCKS:
            idx=r["phase"],r["source"],r["effect"]
            assert idx not in extra[key]
            extra[key][idx]=common(r)
    assert len(curves)==8 and set(extra)==set(curves)
    result=[]
    first=("resnet","288","1")
    for key in sorted(curves,key=lambda x:(x!=first,tuple(EXPECTED).index(x[0]),int(x[1]),int(x[2]))):
        m,size,batch=key
        items=sorted(curves[key],key=lambda t:t["prefix"])
        assert [t["prefix"] for t in items]==list(range(1,EXPECTED[m]+1))
        summaries=[dict(phase=p,source=s,**{e:extra[key][p,s,e] for e in BLOCKS}) for p in MODES for s in ORIGINS]
        for e,idx in (("first",0),("all",-1)):
            assert all(items[idx][k]==v for k,v in summaries[0][e].items())
        label=f"{names[m]} · {size} × {size} · 批量 {batch}"
        result.append(dict(key="-".join(key),label=label,model=m,size=int(size),batch=int(batch),
                           items=items,contexts=summaries))
    assert sum(len(t["items"]) for t in result)==412
    return result
