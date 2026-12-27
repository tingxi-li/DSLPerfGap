"""Compare the same signatures across host submission and CUDA Graph contexts."""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics as st

from .analyze import DEV, THRESH, DEFAULT
from .context import ARMS, NAMES, MODES, ROOT, complete_prs, schedule
from .design import read
from .stats import data, pair, write_csv


def trial(log, arm, i, r, smoke=False):
    meta = log[1]
    expect = [(int(x["index"]),x["name"]) for x in schedule(arm,i,r)]
    if smoke:
        expect = [expect[0],expect[-1]]
    assert meta["kind"]=="task" and meta["smoke"]==smoke
    assert (meta["study"],meta["id"],meta["run"]) == (arm,i,r)
    assert list(meta["schedule"]) == [k for k,_ in expect]
    rows = defaultdict(list)
    for x in log:
        if "index" in x:
            rows[x["index"]].append(x)
    passed = 0
    samples = []
    complete = True
    for k,name in expect:
        seq = rows[k]
        if not seq:
            assert not complete
            continue
        assert all(x["name"]==name for x in seq)
        failures = [x["error"] for x in seq if x["kind"]=="failed"]
        if failures:
            complete = False
            continue
        checks = [x for x in seq if x["kind"] in ("check","agreement")]
        assert len(checks)==(12 if arm=="cohort" else 20)
        ok = all(x["valid"] for x in checks)
        passed += int(ok)
        nodes = {x["arm"]:x["kinds"] for x in checks if "kinds" in x}
        assert sorted(nodes) == sorted(NAMES)
        restore, = [x["keys"] for x in seq if x["kind"]=="restore"]
        times = [x for x in seq if x["kind"]=="time"]
        assert sorted(x["phase"] for x in times)==list(MODES)
        for row in times:
            assert len(row["order"])==31 and all(sorted(g)==sorted(NAMES) for g in row["order"])
            s = row["samples"]
            assert sorted(s)==sorted(NAMES) and all(len(a)==31 for a in s.values())
            main = pair(s["old"],s["new"])
            aa = pair(s["old"],s["aa"])
            samples.append(dict(study=arm,id=i,index=k,name=name,run=r,mode=row["phase"],
                                valid=int(ok),aa=aa["ratio"],aa_delta=aa["delta"],restore=" ".join(restore),
                                old_kernel=nodes["old"].count(0),new_kernel=nodes["new"].count(0),
                                old_nodes=len(nodes["old"]),new_nodes=len(nodes["new"]),**main))
    fail = next((x["error"].strip() for x in log if x["kind"]=="failed"),"")
    if not complete:
        assert fail
    return (dict(study=arm,id=i,run=r,expected=len(expect),valid_cases=passed,
                 timed=len(samples)//3,all_valid=int(passed==len(expect)),error=fail[-450:]),samples)


def combine(values, cell):
    a,b,c = sorted(values,key=lambda x:x["run"])
    assert [x["run"] for x in (a,b,c)]==[0,1,2]
    assert a["name"]==b["name"]==c["name"]==cell["name"]
    row = {k:a[k] for k in ("study","id","index","name","mode","old_kernel","new_kernel",
                            "old_nodes","new_nodes","restore")}
    row.update(pr=int(cell["pr"]),dev=int(cell["dev"]),label=int(cell["harmed"]),
               original_alarm=int(cell["alarm"]),original_ratio0=float(cell["ratio0"]),
               original_ratio1=float(cell["ratio1"]),original_ratio2=float(cell["ratio2"]),
               node_stable=int(all(x[k]==a[k] for k in ["old_kernel","new_kernel"] for x in [b,c])))
    for j,x in enumerate((a,b,c)):
        row.update({k+str(j):x[k] for k in ("ratio","lo","hi","delta","old_us","new_us","aa","aa_delta")})
    lower = min(b["lo"],c["lo"])
    row.update(lower=lower,upper=max(b["hi"],c["hi"]),harm=int(lower>THRESH),
               floor2=int(lower>THRESH and min(b["delta_lo"],c["delta_lo"])>2),
               aa_ok=int(all(1/1.05<=x["aa"]<=1.05 or abs(x["aa_delta"])<2 for x in [b,c])))
    return row


def load_tables(tables, arms):
    p, data_rows = {}, {}
    for native in (False,True):
        eligible = [arm for arm in arms if (arm=="native")==native]
        if not eligible:
            continue
        prefix = "native_" if native else ""
        for x in read(tables/(prefix+"prs.csv")):
            if x["study"] in eligible and x["complete"]=="1":
                sel = x["study"],int(x["id"])
                p[sel] = x
        for row in read(tables/("native_cells.csv" if native else "pairs.csv")):
            id = row["study"],int(row["id"])
            if id in p:
                data_rows[id,int(row["index"])] = row
    return p,data_rows


def report(arms=ARMS,root=ROOT,tables=DEFAULT,dest=DEFAULT):
    inventory, trials, cells, decisions = [],[],[],[]
    prs, design = load_tables(tables,arms)
    chosen = complete_prs(tables,arms)
    assert sorted(chosen)==sorted(set(prs)-{("cohort",139)})
    for arm,i in chosen:
        key = arm,i
        p = prs[key]
        ok = True
        runs = defaultdict(list)
        for r in range(3):
            stats, tim = trial(data(root/arm/f"{i}-{r}.jsonl.gz"),arm,i,r)
            ok &= bool(stats["all_valid"])
            inventory.append(stats)
            trials.extend(tim)
            for row in tim:
                runs[row["index"],row["mode"]].append(row)
        for method in MODES:
            cohort = p.get("series") or ("native" if p["independent"]=="1" else "native_recheck")
            line = dict(study=arm,series=cohort,project=p["project"],pr=p["pr"],id=i,mode=method,
                        url=p["url"],complete=int(ok),original_admit=int(p["primary"]),
                        original_harm=int(p["harm"]))
            decisions.append(line)
            if not ok:
                continue
            sample = [combine(rows,design[key,k]) for (k,m),rows in runs.items() if m==method]
            assert len(sample)==stats["expected"]
            cells.extend(sample)
            dev=[v for v in sample if v["dev"]]
            rest=[v for v in sample if not v["dev"]]
            assert len(rest)==int(p["n_held"]) and rest and dev
            loss=[v for v in rest if v["label"]]
            gains=[1/st.geometric_mean(v[f"ratio{r}"] for v in dev) for r in range(3)]
            medmax=[max(v[f"ratio{r}"] for v in dev) for r in range(3)]
            admits=[g>=DEV and w<=THRESH for g,w in zip(gains,medmax,strict=True)]
            line.update(admit=int(admits[0]),stable_gate=int(all(admits)),dev_gain=gains[0],
                        harm=max(v["harm"] for v in rest),n_loss=sum(v["harm"] for v in rest),
                        floor2=max(v["floor2"] for v in rest),n_same=sum(v["harm"] for v in loss),
                        same=int(any(v["harm"] for v in loss)), n_original=len(loss),
                        harm_aa=max(v["harm"]*v["aa_ok"] for v in rest),
                        same_aa=int(any(v["harm"] and v["aa_ok"] for v in loss)),
                        aa_bad=sum(1-v["aa_ok"] for v in sample))
    table = []
    for name in sorted({x["series"] for x in decisions}):
        for mode in MODES:
            items = [x for x in decisions if x["series"]==name and x["mode"]==mode]
            complete = [x for x in items if x["complete"]]
            base = [x for x in complete if x["original_admit"]]
            pos = [x for x in base if x["original_harm"]]
            admitted = [x for x in complete if x["admit"]]
            table.append(dict(series=name,mode=mode,attempted=len(items),complete=len(complete),
                              old_admit=len(base),old_loss=len(pos),readmit=sum(x["admit"] for x in base),
                              same=sum(x["same"] for x in pos),same_aa=sum(x["same_aa"] for x in pos),
                              original_cells=sum(x["n_original"] for x in pos),
                              same_cells=sum(x["n_same"] for x in pos),
                              base_any=sum(x["harm"] for x in base),admitted=len(admitted),
                              harmful=sum(x["harm"] for x in admitted),
                              harmful_aa=sum(x["harm_aa"] for x in admitted),
                              floor2=sum(x["floor2"] for x in admitted)))
    for name,items in [("inventory",inventory),("runs",trials),("pairs",cells),
                       ("prs",decisions),("counts",table)]:
        write_csv(dest/f"context_{name}.csv",items)
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",nargs="+",default=ARMS,choices=ARMS)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--tables",type=Path,default=DEFAULT)
    p.add_argument("--dest",type=Path,default=DEFAULT)
    a=p.parse_args()
    print(*report(a.arm,a.root,a.tables,a.dest),sep="\n")
