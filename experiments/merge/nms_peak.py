"""Review factual per-image PyTorch allocator peaks against detector decisions."""
from argparse import ArgumentParser
from collections import Counter
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import by
from .nms_cases import PAIRS, sites
from .stats import write_csv

KEY=("model","config","pr","phase")
FACT=("rpn","roi","head","full")
REJECT=("invalid","unstable","inactive","aa_mismatch")
LABELS=("identical","higher","lower","mixed")


def key(t):
    return t["model"],t.get("cap",t.get("config")),t["phase"]


def id_key(t):
    return (*key(t),int(t["run"]),int(t["slot"]),int(t["image_id"]))


def use(t):
    return t["phase"] in FACT and t["scope"]==("all" if t["phase"]=="full" else "site")


def records(arms,requests):
    pool={}
    for t in arms:
        if t["phase"] not in FACT:
            continue
        a=pool.setdefault(id_key(t),{})
        assert t["arm"] not in a
        a[t["arm"]]=t
    checked=set()
    for t in requests:
        if not use(t) or not int(t["pr"]):
            continue
        head=id_key(t)
        model,cfg,phase,run,slot,img=head
        p=int(t["pr"])
        a=pool[head]
        x,y=PAIRS[p]
        group=[a[tag] for tag in (x,x+"_aa",y,"stock")]
        assert int(t["valid"])==all(int(z["valid"]) for z in group)
        old,aa,new,stock=[int(z["peak_bytes"]) for z in group]
        assert min(old,aa,new,stock)>=0
        assert (p,head) not in checked
        checked.add((p,head))
        yield dict(model=model,config=cfg,pr=p,phase=phase,run=run,slot=slot,image_id=img,
                   active=int(t["active"]),valid=int(t["valid"]),old=old,duplicate=aa,new=new,
                   stock=stock,aa_diff=aa-old,delta=new-old,delta_dup=new-aa)
    assert {h for p,h in checked}==set(pool)


def decision(status,aa,deltas):
    if status in REJECT:
        return status
    assert status in ("loss","gain","bounded","open") and deltas
    if any(aa):
        return "aa_mismatch"
    if min(deltas)<0:
        return "mixed" if max(deltas)>0 else "lower"
    return "identical" if max(deltas)==0 else "higher"


def comparisons(samples,effects):
    index={}
    for t in effects:
        if use(t) and int(t.get("pr",8925)):
            m,c,p=key(t)
            k=(m,c,int(t.get("pr",8925)),p)
            assert k not in index
            index[k]=t
    groups=by(samples,KEY)
    assert set(index)==set(groups)
    for k,g in sorted(groups.items()):
        t=index[k]
        assert len(g)==len({x["image_id"] for x in g})==36
        assert Counter(q["run"] for q in g)==Counter({0:12,1:12,2:12})
        assert sum(q["valid"] for q in g)==int(t["valid"])
        assert sum(q["active"] for q in g)==int(t["active"])+int(t.get("screen_active",0))
        aa=[q["aa_diff"] for q in g]
        delta=[q["delta"] for q in g]
        label=decision(t["decision"],aa,delta)
        if label in LABELS:
            assert all(q["valid"] for q in g) and any(q["active"] for q in g)
            assert all(q["delta"]==q["delta_dup"] for q in g)
        yield dict(**dict(zip(KEY,k)),valid=t["valid"],active=sum(q["active"] for q in g),
                   time=t["decision"],ratio=t["ratio"],time_lo=t["lo"],time_hi=t["hi"],
                   memory=label,nonzero_aa=sum(v!=0 for v in aa),different=sum(v!=0 for v in delta),
                   positive=sum(v>0 for v in delta),negative=sum(v<0 for v in delta),
                   median_old=median(q["old"] for q in g),median_new=median(q["new"] for q in g),
                   median_delta=median(delta),minimum=min(delta),maximum=max(delta))


def paired(cells):
    for k,g in sorted(by(cells,KEY[:3]).items()):
        m,c,p=k
        entries={q["phase"]:q for q in g}
        parts=sites(m)
        assert set(entries)==set((*parts,"full")) and len(entries)==len(g)
        model=entries["full"]
        active=[z for z in parts if entries[z]["memory"] in LABELS]
        rejected=[z for z in parts if entries[z]["memory"] in ("invalid","unstable","aa_mismatch")]
        local=[z for z in active if entries[z]["memory"]!="identical"]
        usable=model["memory"] in LABELS and not rejected and bool(active)
        yield dict(model=m,config=c,pr=p,sites=len(parts),active=len(active),
                   local_changes=len(local),changed="|".join(local),excluded="|".join(rejected),
                   full=model["memory"],latency=model["time"],usable=int(usable),
                   local_only=int(usable and bool(local) and model["memory"]=="identical"),
                   both=int(usable and bool(local) and model["memory"]!="identical"),
                   neither=int(usable and not local and model["memory"]=="identical"),
                   full_only=int(usable and not local and model["memory"]!="identical"))


def effect_keys(rows,replication):
    """Restore the two constants omitted by the single-model cap report."""
    if not replication:
        return rows
    from .nms_cap_plan import MODEL,PR
    assert all(q.get("model",MODEL)==MODEL and int(q.get("pr",PR))==PR and "cap" in q for q in rows)
    return [dict(q,model=MODEL,pr=PR) for q in rows]


def main(replication=False,dest=RESULTS/"tables"):
    prefix="nms_cap" if replication else "nms_model"
    def column(suffix):
        return read(dest/(prefix+"_"+suffix+".csv"))
    samples=list(records(column("arms"),column("requests")))
    cells=list(comparisons(samples,effect_keys(column("effects"),replication)))
    together=list(paired(cells))
    assert len(samples)==len(cells)*36 and len(cells)==(6 if replication else 255)
    assert len(together)==(2 if replication else 105)
    assert all(t["usable"]==sum(t[k] for k in ("both","neither","full_only","local_only")) for t in together)
    for tag,rows in (("observations",samples),("peaks",cells),("peak_pairs",together)):
        label=prefix+"_"+tag
        write_csv(dest/(label+".csv"),rows)
        print(label,len(rows))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--replication",action="store_true")
    main(cli.parse_args().replication)
