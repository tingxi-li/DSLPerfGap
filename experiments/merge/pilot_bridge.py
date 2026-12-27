"""Link historical inputs to the new work without pooling samples. See BRIDGE.md."""
from collections import Counter
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.pilot import model_report as selection
from experiments.pilot import report as old
from experiments.pilot.assets import REV
from .build import HERE
from .design import read
from .graph_report import ROOT, by
from .stats import write_csv


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history(entry, cases):
    idx = {int(c["index"]): c["name"] for c in cases}
    files, trials = [], {}
    for r in range(3):
        p = old.RESULTS/"external"/f"{entry.split('/')[1]}-{r}.jsonl.gz"
        files.append(digest(p))
        rows = old.read(p)
        assert (rows[1]["entry"], rows[1]["rev"], rows[1]["run"]) == (entry, REV, r)
        for row in rows:
            if row["kind"] == "time":
                k = row["index"]
                assert idx[k] == row["workload"] and row["hw"]["other"] == 0
                assert len(row["order"]) == 21 and row["valid"]["target"]
                assert (r, k) not in trials
                trials[r, k] = row
    assert len(trials) == 18
    eligible = all("compile" in x["samples"] and x["valid"].get("compile") for x in trials.values())
    base = "compile" if eligible else "direct"
    out = {k:old.ratio(t["samples"]["target"], t["samples"][base]) for k, t in trials.items()}
    return files, base, out


def bridge(dest):
    original = by(read(old.HERE/"matrix.csv"), ("entry",))
    cases = by([x for x in read(dest/"pairs.csv") if x["series"] == "pilot"], ("id",))
    pr = {x["id"]:x for x in read(dest/"prs.csv") if x["series"] == "pilot"}
    frames = [x for x in read(HERE/"frame.csv") if x["series"] == "pilot"]
    assert {k[0] for k in original} == {x["entry"] for x in frames}
    rows, labels = [], []
    for f in frames:
        entry = f["entry"]
        a = original[entry,]
        assert len(a) == 6 and a[0]["size_rank"] == "0"
        rec = dict(id=f["id"], pr=entry.split("/")[1], url=f["pr"], entry=entry,
                   op=f["kernel"], status=f["status"],
                   complete_pilot=int(f["status"] != "pilot incomplete"))
        rows.append(rec)
        if f["status"] != "measured":
            continue
        matched = {c["index"]:c for c in cases[f["id"],]}
        one = pr[f["id"]]
        assert one["dev"] == a[0]["name"]
        files, base, times = history(entry, a)
        prior, fixed = [], []
        for j, c in enumerate(a):
            cur = matched[c["index"]]
            assert cur["name"] == c["name"] and int(cur["dev"]) == int(j == 0)
            x, y, z = (times[r, int(c["index"])] for r in range(3))
            was = int(y[1] > 1.2 and z[1] > 1.2)
            now = int(cur["harmed"])
            labels.append(dict(id=f["id"], pr=rec["pr"], name=c["name"], dev=int(j == 0),
                               before_source=base, before_ratio0=x[0], before_ratio1=y[0],
                               before_ratio2=z[0], before_lo1=y[1], before_lo2=z[1], before_harm=was,
                               fixed_ratio0=cur["ratio0"], fixed_ratio1=cur["ratio1"],
                               fixed_ratio2=cur["ratio2"], fixed_harm=now))
            if j:
                prior.append(was)
                fixed.append(now)
            else:
                rec.update(historical_gain=1/x[0], historical_admit=int(1/x[0] >= 1.10))
        rec.update(fixed_gain=one["dev_gain"], fixed_admit=int(one["admit"]),
                   before_source=base, dev=one["dev"], historical_harms=sum(prior),
                   matched_harms=sum(fixed), expanded_harms=int(one["n_harm_held"]),
                   expanded_n=int(one["n"]), historical_digests="|".join(files))
    assert len(rows) == 34 and sum(x["complete_pilot"] for x in rows) == 32
    keep = [x for x in rows if x["status"] == "measured"]
    assert len(keep) == 17 and len(labels) == 102
    write_csv(dest/"original_prs.csv", rows)
    write_csv(dest/"original_matched.csv", labels)
    print("funnel", dict(Counter(x["status"] for x in rows)))
    print("admissions", dict(Counter((x["historical_admit"], x["fixed_admit"]) for x in keep)),
          "held cases", dict(Counter((x["before_harm"], x["fixed_harm"]) for x in labels if not x["dev"])))


def historic_selection(dest):
    """Rebuild from the four original graph captures. Never write to the historical folder."""
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = []
        for model in ("qwen", "tiny"):
            for i in (0, 1):
                p = old.RESULTS/f"{model}{i}.jsonl.gz"
                shutil.copyfile(p, tmp/p.name)
                files.append(dict(file=p.name, digest=digest(p)))
        old.model_tables(tmp)
        choices = list(selection.deployments(tmp))
        for name, rows in (("decisions", choices), ("summary", selection.summary(choices)),
                           ("agreement", selection.agreement(choices)),
                           ("costs", selection.timing_cost(tmp)), ("inputs", files)):
            old.save(dest/f"historical_{name}.csv", rows)
        for name in ("measurements", "choices", "model_arms", "correctness"):
            shutil.copyfile(tmp/(name+".csv"), dest/f"historical_{name}.csv")
        assert len(read(dest/"historical_model_arms.csv")) == 160


if __name__ == "__main__":
    bridge(ROOT)
    historic_selection(ROOT)
