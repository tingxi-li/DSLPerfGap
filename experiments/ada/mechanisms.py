"""Align the four assignment interventions and the paired FBGEMM layouts on both GPUs."""
from collections import Counter
from math import isfinite

from .primary import PREVIOUS, read, write
from .studies import SIDES, keyed, paired


def endpoints(folder):
    """Trace each statement about reversal back to the native measurements at A and B."""
    sources = PREVIOUS, folder
    main = [keyed(d, "mapping_primary", ("pr", "method", "scope")) for d in sources]
    assert main[0].keys() == main[1].keys() and len(main[0]) == 24
    scores = []
    for path in sources:
        rows = [r for r in read(path / "mapping_effects.csv") if r["kind"] == "cell" and r["test"] == "historical"]
        index = {(r["pr"], r["method"], r["scope"], r["index"]): r for r in rows}
        assert len(index) == len(rows)
        scores.append(index)
    for key, a in main[0].items():
        b = main[1][key]
        assert all(a[k] == b[k] for k in "pr pair a b axis a_m a_l b_m b_l role method scope".split())
        for side in ("a", "b"):
            entry = dict(pr=a["pr"], scope=a["scope"], method=a["method"], endpoint=side, index=a[side],
                         m=a[side + "_m"], length=a[side + "_l"])
            for prefix, raw, cells in zip(SIDES, (a, b), scores, strict=True):
                measurement = cells[*key, raw[side]]
                assert measurement["m"] == entry["m"] and measurement["length"] == entry["length"]
                assert measurement["label"] == raw["native_" + side]
                assert int(raw["reversal"]) == int({raw["native_a"], raw["native_b"]} == {"gain", "loss"})
                for k in ("stable", "ratio1", "ratio2", "ratio", "lo", "hi", "delta", "dlo", "dhi", "label"):
                    entry[prefix + "native_" + k] = measurement[k]
                for k in ("ratio", "lo", "hi", "delta", "dlo", "dhi", "sign", "minus2"):
                    entry[prefix + "control_" + k] = raw[f"{side}_{k}"]
            yield entry


def layouts(folder, out):
    """Require identical offsets across devices and across the two different operators."""
    inputs = list(paired(folder, "sparse_transfer_inputs",
        "phase policy bits length bags used spacing graph orientation shape empty peak bounds reduction family "
        "new y offsets0 offsets1 offsets2 offsets3",
        "bounds_label bounds_joint_label bounds_ratio bounds_gap bounds_plus2 bounds_joint_plus2 "
        "sum_label sum_joint_label sum_ratio sum_gap sum_plus2 sum_joint_plus2", 330))
    index = {(r["phase"], r["bounds"], r["reduction"]): r for r in inputs}
    assert len(index) == 330 and {k[0] for k in index} == {"write", "repeat"}
    for (phase, a, b), row in index.items():
        for i in range(4):
            value = row[f"offsets{i}"]
            assert len(value) == 64 and value == index["write", a, b][f"offsets{i}"]
    write(out / "sparse_inputs.csv", inputs)

    fields = [f"{op}_{variant}_{metric}" for op in ("bounds", "sum")
              for variant in ("a", "b", "on", "int") for metric in ("label", "joint_label", "ratio", "gap")]
    pairs = list(paired(folder, "sparse_transfer_pairs",
        "phase policy bits length bags spacing graph orientation shape new category bounds_a bounds_b sum_a sum_b",
        " ".join(fields), 276))
    summary = []
    for row in pairs:
        for end in ("a", "b"):
            ref = index[row["phase"], row["bounds_" + end], row["sum_" + end]]
            for board in SIDES:
                for op in ("bounds", "sum"):
                    for k in ("label", "joint_label", "ratio", "gap"):
                        assert row[f"{board}{op}_{end}_{k}"] == ref[f"{board}{op}_{k}"]
    for phase in ("write", "repeat"):
        for group, n in (("skew", 63), ("histogram", 63), ("order", 12)):
            data = [r for r in pairs if (r["phase"], r["category"]) == (phase, group)]
            assert len(data) == n
            for op in ("bounds", "sum"):
                for method in ("label", "joint_label"):
                    for metric in ("on", "int", "flip"):
                        def event(r, board):
                            def label(which):
                                return r[f"{board}{op}_{which}_{method}"]
                            if metric == "flip":
                                a, b = label("a"), label("b")
                                return f"{a}_{b}" if {a, b} == {"loss", "gain"} else "no_flip"
                            return label(metric)

                        counts = Counter(tuple(event(r, board) for board in SIDES) for r in data)
                        for (old, new), count in sorted(counts.items()):
                            summary.append(dict(phase=phase, group=group, op=op, method=method, metric=metric,
                                                a100=old, rtx6000_ada=new, count=count, n=n))
    write(out / "sparse_pairs.csv", pairs)
    write(out / "sparse_transitions.csv", summary)


def unused(folder):
    inputs = ("pr", "group", "category", "source", "target", "spacing", "base", "alternative",
              "module", "switch", "phase")
    before, after = (keyed(d, "bags_pairs", inputs) for d in (PREVIOUS, folder))
    assert before.keys() == after.keys()
    cells = [keyed(d, "bags_cells", ("phase", "index")) for d in (PREVIOUS, folder)]
    for k, first in before.items():
        if first["category"] != "unused":
            continue
        assert first["pr"] == "7021"
        row = {f: first[f] for f in inputs}
        for prefix, r, bank in zip(SIDES, (first, after[k]), cells, strict=True):
            a, b = (bank[r["phase"], r[name]] for name in ("source", "target"))
            for field in ("pr", "batch", "length", "bits", "bags", "used"):
                assert row.setdefault(field, a[field]) == a[field] == b[field]
            assert (a["padding"], b["padding"]) == ("0", "1")
            assert (a["new"] != b["new"]) == (r["switch"] == "1")
            for tag, item in (("short", a), ("long", b)):
                for field in ("threshold", "new"):
                    assert row.setdefault(f"{tag}_{field}", item[field]) == item[field]
            assert r["has_fixed"] == str(int(r["phase"] in ("write", "repeat")))
            for measure in ("direct", "off", "thread"):
                for f in ("ratio", "label", "joint_label"):
                    val = row[prefix + measure + "_" + f] = r[measure + "_" + f]
                    if val and f == "ratio":
                        assert isfinite(float(val)) and float(val) > 0
            for tag in ("", "joint_"):
                status = tag + "label"
                if r["has_fixed"] == "1":
                    both = all(r[v + "_" + status] == "inside" for v in ("off", "thread"))
                    resolved = both and r["direct_" + status] in ("gain", "loss")
                    assert int(r[tag + "fixed"]) == both and int(r[tag + "resolved"]) == resolved
                for field in ("fixed", "resolved"):
                    row[prefix + tag + field] = r[tag + field]
        yield row


def compare(folder, out):
    evidence = list(endpoints(folder))
    assert len(evidence) == 48
    write(out / "mapping_endpoints.csv", evidence)
    layouts(folder, out)
    changed = list(unused(folder))
    assert len(changed) == 164
    write(out / "unused_suffix.csv", changed)

