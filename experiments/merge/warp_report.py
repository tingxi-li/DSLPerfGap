"""Two callers, one optimization lineage. Offline, including static controls."""
from statistics import median
import numpy as np

from .build import RESULTS
from .cub_build import digest
from .graph_report import ROOT, by
from .stats import data, pair, bound, write_csv
from .warp_build import HISTORY, TYPES, cases, is_target, variants, read, tag, where

RAW = (("old","aa"),("old","new"))
BOTH = (("old_g","new_g"),("old","old_g"),("new","new_g"),("old_g","new_tree"),("new_g","new_tree"))
FIELDS = ("pr","index","op","b","nvalid","rounds","baseline","arm")
N = sum(len(list(cases(pr))) for pr in TYPES)


def static(root):
    binary = {}
    for r in read(root/"warp_builds.csv"):
        key = (int(r["pr"]),r["op"],r["arm"],r["function"])
        assert key not in binary
        binary[key] = r
    for p,op,arm,mode,commit in variants():
        for c in cases(p):
            f = where(c["b"])+"_"+str(c["rounds"])
            rec = binary[p,op,arm,f]
            assert rec["commit"]==commit and rec["binary"]==tag(mode,op)
            assert len(rec["sass"])==64
    return binary


def metrics(sample,base,arm):
    a,b = sample[base],sample[arm]
    return dict(**pair(a,b),tail=bound(np.divide(b,a),2*N))


def extract(rows,meta,build_hash,checks,smoke=False):
    header = rows[1]
    pr = header["pr"]
    assert header["smoke"]==smoke and header["revisions"]==HISTORY[pr]
    assert header["builds"]==build_hash
    planned = list(cases(pr))
    grouped = by([x for x in rows if x["kind"] in ("setup","time","invalid","check")],("index",))
    if not smoke:
        assert set(grouped)=={(j,) for j in range(len(planned))}
    seen = {}
    for (j,),v in sorted(grouped.items()):
        design = planned[j]
        assert all(x["pr"]==pr and x["run"]==header["run"] for x in v)
        assert all(x[k]==a for x in v for k,a in design.items())
        op = design["op"]
        src = seen.setdefault(op,v[0]["input_hash"])
        assert len(src)==64 and all(x["input_hash"]==src for x in v)
        cell = dict(pr=pr,index=j,run=header["run"],**design,target=int(is_target(pr,design)))
        signatures = RAW+(BOTH if design["b"]>0 else ())
        arms = set(k for t in signatures for k in t)
        valid = not any(x["kind"]=="invalid" for x in v)
        verified = [x for x in v if x["kind"]=="check"]
        assert verified and all(set(x["correct"])==arms-{"aa"} for x in verified)
        assert valid==all(x["intact"] and all(x["correct"].values()) and x["ok"] for x in verified)
        for r in verified:
            checks.append(dict(**cell,input_hash=src,stage=r["stage"],intact=int(r["intact"]),
                               valid=int(r["ok"]),**{k:int(y) for k,y in r["correct"].items()}))
        if valid:
            assert [x["stage"] for x in verified]==["initial","graph","timed"]
        records = [x for x in v if x["kind"]=="time"]
        summary = dict(valid=int(valid),stable=0)
        if records:
            setup, = [x for x in v if x["kind"]=="setup"]
            x, = records
            z = x["samples"]
            assert x["phase"]=="graph" and x["prep"]=="evict" and x["inner"]==1
            assert set(z)==arms and all(len(seq)==31 for seq in z.values())
            assert len(x["order"])==31 and all(sorted(o)==sorted(arms) for o in x["order"])
            ref = pair(z["old"],z["aa"])
            summary.update(stable=int(abs(ref["delta"])<2 or 1/1.05<=ref["ratio"]<=1.05),
                           aa_ratio=ref["ratio"],aa_us=ref["delta"],bench_s=x["wall_s"],setup_s=setup["elapsed"])
        else:
            assert not valid
        for a,b in signatures:
            f = where(design["b"])+"_"+str(design["rounds"])
            def info(k):
                return meta[pr,op,"old" if k=="aa" else k,f]
            row = dict(**cell,baseline=a,arm=b,**summary,same_sass=int(info(a)["sass"]==info(b)["sass"]))
            for k in ("redux","shfl","static","ldl","stl"):
                row["base_"+k] = int(info(a)[k])
                row[k] = int(info(b)[k])
            if records:
                row.update(metrics(z,a,b))
            yield row


def summarize(obs):
    for key,seq in by(obs,FIELDS).items():
        a,b,c = sorted(seq,key=lambda x:x["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        keep = ("target","same_sass","base_redux","redux","base_shfl","shfl",
                "base_static","static","base_ldl","ldl","base_stl","stl")
        assert all(a[k]==r[k] for k in keep for r in seq)
        out = dict(zip(FIELDS,key),**{k:a[k] for k in keep})
        out["valid"] = int(all(x["valid"] for x in seq))
        out["stable"] = int(all(x["stable"] for x in seq))
        good = bool(out["valid"] and out["stable"])
        out.update(good=int(good),gain=0,harm=0,adjusted=0,restored=0)
        if all("ratio" in r for r in seq):
            for name in ("old_us","new_us","delta","ratio"):
                out[name] = median(x[name] for x in seq)
            for r in seq:
                for name in ("ratio","delta","lo","hi"):
                    out[name+str(r["run"])] = r[name]
            out["max_aa"] = max(abs(x["aa_ratio"]-1) for x in seq)
            out["lower"] = min(b["lo"],c["lo"])
            out["upper"] = max(b["hi"],c["hi"])
            out["family"] = min(b["tail"],c["tail"])
            gap = min(b["delta"],c["delta"])
            out.update(gain=int(good and out["upper"]<1/1.1),
                       harm=int(good and out["lower"]>1.2 and gap>=2),
                       adjusted=int(good and out["family"]>1.2 and gap>=2),
                       restored=int(good and max(b["ratio"],c["ratio"])<=1.05))
        yield out


def joint(summary):
    for key,rows in by(summary,FIELDS[:-2]).items():
        groups = {(v["baseline"],v["arm"]):v for v in rows}
        ref = groups["old","new"]
        r = {k:v for k,v in ref.items() if k not in ("arm","baseline")}
        r["confirmed_loss"] = r["harm"]
        r["confirmed_gain"] = r["gain"]
        if r["b"]>0:
            g = groups["old_g","new_g"]
            control = groups["old_g","new_tree"]
            change = groups["new_g","new_tree"]
            r.update(confirmed_loss=min(g["harm"],r["harm"]),confirmed_gain=min(g["gain"],r["gain"]),
                     identical_to_guard=min(groups["old","old_g"]["same_sass"],groups["new","new_g"]["same_sass"]),
                     restored_by_tree=control["restored"],new_matches_tree=change["same_sass"])
            for name,x in (("guard",g),("tree",control),("switch",change)):
                for k in ("ratio","good","harm","gain","adjusted","base_redux","redux","base_shfl","shfl"):
                    r[name+"_"+k] = x.get(k)
        yield r


def gate(all_cells):
    for (pr,),seq in by(all_cells,("pr",)).items():
        r, = [x for x in seq if x["target"]]
        remaining = [x for x in seq if not x["target"]]
        yield dict(pr=pr,url=HISTORY[pr]["url"],cells=len(seq),good=sum(x["good"] for x in seq),
                   target=r["index"],operator=r["op"],valid=r["good"],speedup=1/r["ratio0"] if r["good"] else None,
                   admitted=int(r["good"] and r["ratio0"]<=1/1.1),target_gain=r["confirmed_gain"],
                   harm=sum(x["confirmed_loss"] for x in remaining),
                   streaming=sum(x["confirmed_loss"] for x in remaining if x["rounds"]==1),
                   resident=sum(x["confirmed_loss"] for x in remaining if x["rounds"]==128),
                   adjusted=sum(min(x["adjusted"],x.get("guard_adjusted",1)) for x in remaining))


def main(root=RESULTS,dest=ROOT):
    builds = static(root)
    stamp = digest(root/"warp_builds.csv")
    checks = []
    rows = [r for p in TYPES for j in range(3)
            for r in extract(data(root/"warp"/f"{p}-{j}.jsonl.gz"),builds,stamp,checks)]
    table = list(summarize(rows))
    cells = list(joint(table))
    assert len(cells)==N
    assert len({(r["pr"],r["run"],r["op"],r["input_hash"]) for r in checks})==3*sum(map(len,TYPES.values()))
    assert len({r["input_hash"] for r in checks})==3*sum(map(len,TYPES.values()))
    targets = list(gate(cells))
    for name,content in (("warp_checks",checks),("warp_runs",rows),("warp_contrasts",table),
                         ("warp",cells),("warp_targets",targets)):
        write_csv(dest/(name+".csv"),content)
    for r in targets:
        print(r["pr"],r["admitted"],r["harm"],r["good"],r["cells"])


if __name__=="__main__":
    main()
