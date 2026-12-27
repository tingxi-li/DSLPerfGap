"""Audit all model assignments and count sensitivities without third-party packages."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
from math import comb,isclose
from pathlib import Path

TABLE=Path(__file__).resolve().parent/"results/tables"
OLDER={11053:32,46170:20,122970:76,40941:120,45312:120,78409:108,72225:56,38602:20}
EXTRA={10441:8,103314:8,115013:8,32396:8,4233:8,10891:8,125362:4,51131:4}
ALL={**OLDER,**EXTRA,77098:16}
NAMES=("loss","gain","bounded","unresolved","unstable","invalid")
FIELDS=("any_loss","any_gain","both","rejected_draw","only_rejected")


def read(name):
    with (TABLE/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def sample(counts,k):
    # Enumerate feasible allocations across all six outcomes. Count combinations,
    # using no subtraction of overlapping events.
    tally=[0]*5
    sums=0
    def walk(pos,rem,profile,ways):
        nonlocal sums
        if pos==6:
            if rem:
                return
            sums+=ways
            a,b,c,d,e,f=profile
            for i,v in enumerate((a,b,a*b,e+f,int(e+f==k))):
                if v:
                    tally[i]+=ways
            return
        n=counts[NAMES[pos]]
        for m in range(min(n,rem)+1):
            walk(pos+1,rem-m,profile+[m],ways*comb(n,m))
    walk(0,k,[],1)
    assert sums==comb(sum(counts.values()),k)>0
    return {v:F(tally[i],sums) for i,v in enumerate(FIELDS)}


def inputs():
    for q in read("published_deployments"):
        p=int(q["pr"])
        assert p in OLDER
        yield p,q["model"],q["setting"],q["status"],q["ratio"],q["table"]
    for q in read("unflagged_settings"):
        p=int(q["pr"])
        assert p in EXTRA
        key=f'{q["context"]} batch={q["batch"]} n={q["length"]} {q["dtype"]}'
        yield p,q["model"],key,q["full_label"],q["full_ratio"],"unflagged_settings"
    for q in read("rms_model_cells"):
        if (q["phase"],q["arm"],q["ref"])!=("model","new","old"):
            continue
        assert q["contrast"]=="all" and q["calls_old"]=="0"
        key=f'{q["context"]} batch={q["batch"]} n={q["prompt"]} prefix={q["prefix"]} bf16'
        yield 77098,q["model"],key,q["label"],q["ratio"],"rms_model_cells"


def main():
    local={int(x["pr"]):x for x in read("balanced_changes")
           if (x["budget"],x["rule"],x["design"])==("2","loss","held")}
    source={int(x["pr"]):x for x in read("published_models")}
    assert source.keys()==local.keys()==ALL.keys()
    assert len({v["url"] for v in source.values()})==len(source)==17
    original={}
    for p,model,key,label,value,table in inputs():
        k=p,model,key
        assert k not in original
        original[k]=({"inside":"bounded","open":"unresolved"}.get(label,label),value,table)
    assert len(original)==624
    cells=defaultdict(list)
    for t in read("consumer_settings"):
        p=int(t["pr"])
        label,value,table=original.pop((p,t["model"],t["setting"]))
        assert t["status"]==label and t["table"]==table and label in NAMES
        assert t["study"]==("original" if p in OLDER else "additional" if p in EXTRA else "rms")
        assert t["url"]==source[p]["url"]
        if label in NAMES[4:]:
            assert t["eligible"]=="0" and not t["ratio"] and not t["pct"]
        else:
            assert t["eligible"]=="1" and float(t["ratio"])==float(value)>0
            assert isclose(float(t["pct"]),100*(float(value)-1),abs_tol=1e-10)
        cells[p].append(t)
    assert not original and {p:len(z) for p,z in cells.items()}==ALL
    changes=read("consumer_changes")
    assert len(changes)==17 and {int(t["pr"]) for t in changes}==set(ALL)
    mass={}
    for q in changes:
        p=int(q["pr"])
        assert q["url"]==source[p]["url"] and q["sample"]==source[p]["sample"]==local[p]["sample"]
        assert q["phase"]==source[p]["phase"]==local[p]["phase"] and int(q["settings"])==ALL[p]
        assert all(q[k]==local[p][k] for k in ("held_loss","edited_loss","held_inputs","edited_inputs","held_stable","edited_stable"))
        assert q["held_inputs"]=="16" and (int(q["held_loss"])>0)==(p in OLDER)
        selected=cells[p]
        assert len({x["model"] for x in selected})==int(q["models"])
        counts=Counter(x["status"] for x in selected)
        assert all(counts[k]==int(q[k]) for k in NAMES)
        assert int(q["eligible"])==sum(counts[k] for k in NAMES[:4])
        assert int(q["both"])==int(min(counts["gain"],counts["loss"])>0)
        for k in ("loss","gain"):
            assert int(q[k+"_models"])==len({x["model"] for x in selected if x["status"]==k})
            assert int(q["any_"+k])==int(counts[k]>0)
        for k in (1,4):
            mass[p,k]=sample(counts,k)
    for t in read("consumer_draws"):
        v=mass[int(t["pr"]),int(t["k"])]
        assert all(isclose(float(t[x]),float(v[x]),abs_tol=1e-13) for x in FIELDS)
    membership={"original":set(OLDER),"additional":set(EXTRA),"rms":{77098},
                "complement":set(ALL)-set(OLDER),"all":set(ALL)}
    seen=set()
    for t in read("consumer_groups"):
        sample_key=t["sample"]
        items=[q for q in changes if int(q["pr"]) in membership[t["group"]]
               and sample_key in ("all",q["sample"])]
        assert items and len(items)==int(t["changes"])
        assert (t["group"],sample_key) not in seen
        seen.add((t["group"],sample_key))
        for k in (*NAMES,"both","eligible","settings","any_loss","any_gain","edited_loss","held_loss"):
            assert sum(int(q[k]) for q in items)==int(t[k])
        for n in (1,4):
            for k in FIELDS:
                value=sum(mass[int(q["pr"]),n][k] for q in items)
                assert isclose(float(t[k+str(n)]),float(value),abs_tol=1e-13)
    assert all((s,"all") in seen for s in membership)
    print("All 17 PRs and 624 assignments checked, including all count-matched sensitivities")


if __name__=="__main__":
    main()
