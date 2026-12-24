"""Inspect memory-limited validation and the order control for dequantization."""
import math
from statistics import median

from .awq import ENTRY, FLAGS, ORDERS
from .report import RESULTS, ratio, read, save


def contrast(raw, record):
    info = [x for x in raw if x.get("index") == record["index"]]
    times = [x for x in info if x["kind"] == "time"]
    fields = dict(workload=record["workload"], index=record["index"], run=record["run"],
                  elapsed_s=record["elapsed_s"], peak_gib=record["allocated"]/2**30)
    if not times:
        failed, = [x for x in info if x["kind"] == "failed"]
        return dict(**fields, failure=failed["error"], valid=False)
    time, = times
    samples = time["samples"]
    fields["target_valid"] = time["valid"]["target"]
    fields["valid"] = fields["target_valid"] and time["valid"].get("compile", False)
    for base in ("direct", "compile"):
        if base in samples:
            center, lo, hi = ratio(samples["target"], samples[base])
            fields.update({base+"_us": median(samples[base]), base+"_ratio": center,
                           base+"_lo": lo, base+"_hi": hi})
    fields["target_us"] = median(samples["target"])
    if "compile" not in samples:
        fields["unavailable"] = next(r["error"] for r in info if r["kind"] == "unavailable")
    return fields


def padding(root):
    rows = []
    for i in range(3):
        data = read(root / f"pad_probe{i}.jsonl.gz")
        assert data[1]["rows"] == 8192 and data[1]["run"] == i
        for t in (r for r in data if r["kind"] == "time"):
            for items in t["checks"].values():
                for k in items:
                    assert k["checked"] == sum(math.prod(s) for s in k["shapes"])
                    assert k["passed"] == (k["exact"] and k["upstream"])
        costs = [r for r in data if r["kind"] == "cost"]
        assert [c["index"] for c in costs] == [4, 3]
        for cost in costs:
            item = contrast(data, cost)
            timed = [r for r in data if r.get("index") == cost["index"] and r["kind"] == "time"]
            if timed:
                results = timed[0]["checks"]["target"]
                assert len(results) == 10
                item.update(elements=results[0]["checked"], exact=sum(r["exact"] for r in results))
            rows.append(item)
    save(root / "padding.csv", rows)


def dequantization(root):
    measurements, outcomes = [], []
    signatures = {}
    for mode in FLAGS:
        for first, seq in ORDERS.items():
            rounds = []
            for run in range(3):
                log = read(root / f"awq_{mode}_{first}{run}.jsonl.gz")
                assert log[1]["sequence"] == list(seq) and log[1]["entry"] == ENTRY
                assert log[1]["run"] == run and log[1]["first"] == first and log[1]["mode"] == mode
                for t in (r for r in log if r["kind"] == "time"):
                    signature = t["seed"], t["order"]
                    key = run, t["index"]
                    if all(t["valid"].values()):
                        assert signatures.setdefault(key, signature) == signature
                costs = [r for r in log if r["kind"] == "cost"]
                assert [c["index"] for c in costs] == list(seq)
                records = []
                for j, cost in enumerate(costs):
                    # The runtime also emits records with the same compile_id
                    # and no graph. Count the graph-bearing records only.
                    compiles = [m for m in cost["metrics"] if m["graph_input_count"] is not None]
                    assert len(compiles) == len({m["compile_id"] for m in compiles})
                    values = contrast(log, cost)
                    assert j == cost["position"]
                    records.append(dict(mode=mode, first=first, position=j, packed_cols=cost["columns"],
                                        **values, graphs=len(compiles),
                                        inputs=" ".join(str(m["graph_input_count"]) for m in compiles),
                                        shape_guards=" ".join(str(m["shape_env_guard_count"]) for m in compiles)))
                rounds.append(records)
                measurements.extend(records)
            complete = all(r["valid"] for group in rounds for r in group)
            item = dict(mode=mode, first=first, valid=complete)
            if complete:
                dev, transfer, control = zip(*rounds, strict=True)
                admit = dev[0]["compile_ratio"] <= 1/1.1
                confirm = min(r["compile_lo"] for r in transfer[1:]) > 1.2
                item.update(speedup=1/dev[0]["compile_ratio"], admit=admit,
                            repeat=all(r["compile_ratio"] <= 1/1.1 for r in dev[1:]),
                            harmful=confirm, admitted_harm=admit and confirm,
                            second1=transfer[1]["compile_ratio"], second2=transfer[2]["compile_ratio"],
                            third1=control[1]["compile_ratio"], third2=control[2]["compile_ratio"])
            outcomes.append(item)
    save(root / "awq_order.csv", measurements)
    save(root / "awq_decisions.csv", outcomes)


def tables(root):
    padding(root)
    dequantization(root)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    tables(parser.parse_args().out)
