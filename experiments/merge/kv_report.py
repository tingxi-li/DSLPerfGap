"""Direct Git profile and matched comparison with the extracted attention pair."""
from itertools import product
import statistics as st

from .build import RESULTS
from .graph_report import graph_study, by, ROOT, STUDIES
from .scope_report import attention, equivalent
from .stats import pair, data, write_csv


def mixed(root=RESULTS, dest=ROOT):
    records, checks = [], []
    for r in range(3):
        path = root/"kv_history"/f"mixed-{r}.jsonl.gz"
        rows = data(path)
        assert not rows[1]["smoke"]
        for row in rows:
            if row["kind"] not in ("check","time"):
                continue
            q = ",".join(str(x) for x in row["lengths"])
            cache = ",".join(str(x) for x in row["totals"])
            key = dict(run=r, cache=cache, heads=row["heads"], query=q, phase=row["phase"])
            if row["kind"]=="check":
                checks.append(dict(**key, arm=row["arm"], valid=int(row["passed"]),
                                   same=row.get("parent_exact"),
                                   error=row.get("reference",{}).get("rel_l2")))
                continue
            sample = row["samples"]
            assert len(sample["old"]) == len(row["order"]) == 31
            assert all(sorted(x)==sorted(sample) for x in row["order"])
            choices = [(a,"old") for a in sample if a != "old"]
            if row["phase"]!="write":
                choices += [("hybrid","new"),("both","new"),("hybrid","key")]
                if q=="1,1,1":
                    choices += [("force_new","new"),("force_new","force_old")]
            for arm, ref in choices:
                records.append(dict(**key, prep=row["prep"], arm=arm, baseline=ref,
                                    **pair(sample[ref],sample[arm])))
    keys = ("run","cache","heads","query","phase","arm")
    safety = {tuple(c[k] for k in keys):c["valid"] for c in checks}
    assert len(safety) == len(checks)
    for x in records:
        ident = tuple(x[k] for k in keys[:-1])
        x.update(valid=safety[ident+(x["arm"],)]*safety[ident+(x["baseline"],)])
    result = []
    fields = (*keys[1:],"baseline","prep")
    for vals, cells in by(records,fields).items():
        a,b,c = sorted(cells,key=lambda x:x["run"])
        assert (a["run"],b["run"],c["run"]) == (0,1,2)
        entry = dict(zip(fields,vals))
        ok = min(a["valid"],b["valid"],c["valid"])
        for k in ("ratio","old_us","new_us","delta"):
            entry[k] = st.mean((b[k],c[k]))
        for i,x in enumerate((a,b,c)):
            for k in ("ratio","lo","hi","delta"):
                entry[k+str(i)] = x[k]
        entry.update(valid=ok, low=min(b["lo"],c["lo"]),high=max(b["hi"],c["hi"]),
                     harm20=int(ok and min(b["lo"],c["lo"])>1.20),
                     gain10=int(ok and max(b["hi"],c["hi"])<1/1.1))
        result.append(entry)
    mains = [x for x in result if x["baseline"]=="old" and x["arm"]=="new"]
    assert len(mains)==2*2*4*3*2
    for tag, t in [("checks",checks),("runs",records),("summary",result)]:
        write_csv(dest/f"kv_mixed_{tag}.csv",t)
    print(len(mains), "primary mixed comparisons,", sum(not t["valid"] for t in checks), "bad checks")
    return result


def model(root=RESULTS, dest=ROOT):
    direct = graph_study("kv_history",root,dest)
    extracted = graph_study("attention_scope",root,dest)
    for label, items in attention(direct).items():
        write_csv(dest/("git_"+label+".csv"),items)
    keys = ("pr","model","length","chunk","phase","arm","layer")
    a,b = [{tuple(x[k] for k in keys):x for x in study["summary"]} for study in [direct,extracted]]
    assert a.keys()==b.keys() and len(a)==len(direct["summary"])==len(extracted["summary"])
    for j in range(3):
        for m in {x["model"] for x in direct["summary"]}:
            d,e = [data(root/s/f"{m}-{j}.jsonl.gz") for s in ("kv_history", "attention_scope")]
            assert d[2]["documents"] == e[1]["documents"]
    pairs = []
    for ident,d in a.items():
        e = b[ident]
        row = dict(zip(keys,ident))
        row.update(valid=int(d["valid"] and e["valid"]), gap_pp=100*(d["ratio"]-e["ratio"]))
        for tag,x in [("git",d),("extracted",e)]:
            for k in ["old_us","new_us","ratio","lower","upper","material","stable_aa","delta"]:
                row[tag+"_"+k] = x[k]
        pairs.append(row)
    write_csv(dest/"kv_fidelity.csv",pairs)


if __name__ == "__main__":
    mixed()
    model()
