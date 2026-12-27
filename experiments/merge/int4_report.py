"""Distinguish released dimensions from supported module configurations."""
from .build import RESULTS
from .design import read
from .graph_report import ROOT, by
from .int4_design import grid, phases
from .stats import data, pair, write_csv


def extract(root, run):
    rows = data(root/"int4"/f"grid-{run}.jsonl.gz")
    info, = [r for r in rows if r["kind"] == "config"]
    identity, = read(root/"int4_build.csv")
    assert info["run"] == run and not info["smoke"]
    assert all(identity[k] == value for k, value in info["versions"].items())
    groups = by([x for x in rows if "index" in x], ("index",))
    assert len(groups) == len(grid())
    for y in grid():
        group = groups[y["index"],]
        assert all(all(x[k] == v for k, v in y.items()) for x in group)
        cfg, = [r for r in group if r["kind"] == "weights"]
        active = cfg["configs"]["new"]["cuda"]
        can = int(cfg["can_run_module"])
        assert active == (y["m"]*y["top"] <= 6*y["e"])
        assert cfg["dims"]["w13_qweight"] == [y["e"], y["inner_width"]*2, y["h"]//2]
        assert cfg["dims"]["w2_qweight"] == [y["e"], y["h"], y["inner_width"]//2]
        assert can == (y["inner_width"] != 64)
        assert cfg["group"] == (128 if can else 64)
        if not can:
            eq, = [r for r in group if r["kind"] == "divisor"]
            assert eq["same_weights"]
        measured = by([x for x in group if "phase" in x], ("phase",))
        assert {k[0] for k in measured} == set(phases(y))
        for phase in phases(y):
            records = measured[phase,]
            nodes, = [x["nodes"] for x in records if x["kind"] == "nodes"]
            checks = [x for x in records if x["kind"] == "check"]
            times = {x["prep"]: x for x in records if x["kind"] == "time"}
            assert len(checks) == 36 and sorted(times) == ["evict", "repeat"]
            desc = dict(**y, run=run, module_ok=can, layer_group=cfg["group"],
                        used_group=128 if phase == "released" else cfg["group"], phase=phase,
                        new_path="cuda" if active else "triton")
            for arm in ("old", "new"):
                desc[arm+"_kernels"] = nodes[arm].count(0)
                for part in ("up", "down"):
                    tile = cfg["configs"][arm][part]
                    for key, field in zip(("BLOCK_SIZE_M","BLOCK_SIZE_N","BLOCK_SIZE_K","splits"),
                                          ("m","n","k","splits"), strict=True):
                        desc["_".join((arm, part, field))] = tile[key]
            ok = True
            for (arm,), group_checks in by(checks, ("arm",)).items():
                assert len(group_checks) == 12
                assert {x["iteration"] for x in group_checks} == {"evict","repeat",*map(str, range(10))}
                for field in ("fp32", "paired"):
                    obs = [z[field] for z in group_checks]
                    prefix = arm+"_"+field
                    desc[prefix+"_l2"] = max((z["rel_l2"] for z in obs if z["finite"]), default=None)
                    desc[prefix+"_valid"] = sum(z["passed"] for z in obs)
                    desc[prefix+"_strict"] = sum(z["strict"] for z in obs)
                    ok = ok and all(z["passed"] for z in obs)
            # Normalize dict order, independent of randomized capture order.
            desc = {k: desc[k] for k in sorted(desc)}
            for prep in ("evict", "repeat"):
                x = times[prep]
                assert len(x["order"]) == 31 and all(sorted(p) == ["aa", "new", "old"] for p in x["order"])
                samples = x["samples"]
                assert all(len(v) == 31 for v in samples.values())
                aa = pair(samples["old"], samples["aa"])
                stable = 1/1.05 <= aa["ratio"] <= 1.05 or abs(aa["delta"]) < 2
                yield dict(**desc, prep=prep, valid=int(ok), aa_ratio=aa["ratio"],
                           aa_delta=aa["delta"], stable=int(stable), **pair(samples["old"], samples["new"]))


def combine(rows):
    keys = ("index", "phase", "prep")
    for _, group in by(rows, keys).items():
        r, s, t = sorted(group, key=lambda x: x["run"])
        assert [x["run"] for x in (r, s, t)] == [0, 1, 2]
        fields = list(grid()[0]) + ["phase", "prep", "module_ok", "layer_group", "used_group", "new_path",
                                   "old_kernels", "new_kernels", "new_up_splits", "new_down_splits"]
        y = {k: r[k] for k in fields}
        assert all(all(x[k] == v for k, v in y.items()) for x in group)
        ok = all(z["valid"] for z in group)
        stable = s["stable"] and t["stable"]
        harm = ok and min(s["lo"], t["lo"]) > 1.20
        strict = all(v == 12 for x in group for k, v in x.items() if k.endswith("_strict"))
        y.update(valid=int(ok), strict=int(strict), stable=int(stable), harm=int(harm),
                 material=int(harm and stable and min(s["delta"], t["delta"]) >= 2),
                 gain=int(ok and max(s["hi"], t["hi"]) < 1/1.10))
        for k in ("ratio", "lo", "hi", "old_us", "new_us", "delta", "aa_ratio"):
            y[k] = (s[k]+t[k])/2
            for i, x in enumerate((r, s, t)):
                y[k+str(i)] = x[k]
        yield y


def main(root=RESULTS, dest=ROOT):
    rows = [x for i in range(3) for x in extract(root, i)]
    summary = list(combine(rows))
    assert len(summary) == 4*len(grid())
    for name, records in [("runs",rows), ("cells",summary)]:
        write_csv(dest/f"int4_{name}.csv", records)
    for (p,), cells in by([x for x in summary if x["prep"] == "evict"], ("phase",)).items():
        print(p, len(cells), *(sum(x[k] for x in cells) for k in ("valid", "harm", "material", "gain")))


if __name__ == "__main__":
    main()
