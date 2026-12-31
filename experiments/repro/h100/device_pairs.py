"""Join the two runs with the original device fingerprints, one panel at a time."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from experiments.merge import check_device_keys as keys
from experiments.merge import device_extra, device_model, device_panels, device_review, devices
from experiments.merge.design import read
from experiments.merge.stats import write_csv
from archive import BASE, REPO, ROOT, RUN, digest, publish
from progress import snapshot_lock


# The A100 closeout has nine frozen device CSVs and three further completed
# panels with keys defined in device_extra.py. Other planned panels are paused.
FROZEN = ("kernels", "review", "framework", "models", "later_models", "sequences",
          "neighbors", "light", "greedy")
EXTRA = ("bags", "segments", "coat")

# Hashes come from validated raw-log readers. Several PRs, baselines or controls
# can share the same activation, so report each input position just once.
INPUTS = {
    "vtrace": (("vtrace_settings", "model run dtype batch", "image logits", 204, 204),
               ("vtrace_checks", "model run dtype batch site op m n input", "x parameters", 47184, 5460)),
    "shift": (("shift_checks", "model run dtype site role m n penalty", "image before indicator x gold", 10788, 2766),),
    "shift_full": (("shift_full_checks", "model run request", "image", 4320, 216),),
    "soft_scope": (("soft_scope_requests", "model run request", "image", 3024, 216),),
    "soft_round": (("soft_round_checks", "run score", "image input gold mask", 30, 15),),
    "soft_pad": (("soft_pad_checks", "run score", "image input gold mask", 30, 15),),
    "warper": (("warper_documents", "model run context k doc task", "ids cache logits result", 3240, 3240),),
    "bias_full": (("bias_full_requests", "model run dtype batch request ids", "image reference", 46656, 1728),),
    "bias_local": (
        ("bias_local_runs", "model run dtype site source shape index output",
         "table ids target", 6336, 1584),
    ),
    "zoo": (
        ("zoo_sites", "entry run batch size request site node dtype shape repeat out",
         "digest", 168, 168),
    ),
    "spread": (
        ("spread_checks", "batch size run request position",
         "local input_ids encoder_ids encoded", 189, 189),
    ),
    "backend": (
        ("backend_requests", "model run pr index request doc n q",
         "token_digest inputs history", 870, 870),
    ),
    "tuning": (
        ("tuning_checks", "model run n index request doc",
         "prefix inputs", 1620, 90),
    ),
    "decode_split": (
        ("decode_split_checks", "model run index n request doc",
         "token_digest history inputs page_digest", 3330, 360),
    ),
    "decode_heads": (
        ("decode_heads_checks", "run n index request doc",
         "token_digest inputs history page_digest reference source", 630, 45),
    ),
    "score_path": (
        ("score_path_records", "model index n q dtype run request doc",
         "token_hash ids prefix_hash actual fp32 model_sha eager", 360, 360),
    ),
    "score_fp": (
        ("score_fp_records", "model index n q dtype run request doc",
         "token_hash ids prefix_hash actual fp32 model_sha eager", 324, 324),
    ),
    "sdpa_internal": (
        ("sdpa_internal_records", "model index n q dtype run request doc",
         "token_hash ids prefix_hash sdpa digest_source digest_model digest_cache digest_softmax", 72, 72),
    ),
    "flat": (
        ("flat_checks", "model dtype batch layout run request ids",
         "input", 9408, 1680),
        ("flat_signatures", "model dtype batch layout run slot name shape stride",
         "activation", 2472, 2472),
    ),
    "family": (
        ("family_checks", "model batch run request ids",
         "input", 6174, 882),
    ),
    "checkpoint_forward": (
        ("checkpoint_forward_checks", "model run request image",
         "input old native", 840, 105),
    ),
    "greedy_inputs": (
        ("greedy_inputs", "model context batch run vocab prompt prefix",
         "synthetic ids logits cache predicted_ids producer", 120, 120),
    ),
    "nms": (
        ("nms_inputs", "key run panel n geometry classes distribution",
         "boxes scores labels oracle", 711, 711),
    ),
    "nms_spread": (
        ("nms_spread_inputs", "key panel phase run n classes geometry distribution",
         "boxes scores labels oracle", 180, 180),
    ),
    "nms_rank": (
        ("nms_rank_inputs", "run n size name width groups swapped limit",
         "boxes scores order expected bits", 216, 216),
    ),
    "nms_models": (
        ("nms_model_images", "model run config slot image_id",
         "tensor", 756, 756),
        ("nms_model_calls", "model run config slot image_id phase",
         "boxes scores labels oracle", 1080, 1080),
    ),
    "nms_cap": (
        ("nms_cap_images", "model run pr cap slot image_id",
         "tensor", 72, 72),
        ("nms_cap_calls", "model run pr cap slot image_id phase",
         "boxes scores labels oracle", 828, 828),
    ),
}


def compare_hashes(name, a100, h100, temp):
    """Keep missing or empty tensors distinct from matching nonempty hashes."""
    empty = sha256(b"").hexdigest()
    for stem, identifiers, fields, total, distinct in INPUTS[name]:
        keys, hashes = identifiers.split(), fields.split()
        groups = []
        for root in (a100, h100):
            rows = read(root / (stem + ".csv"))
            assert len(rows) == total, (root, stem, len(rows))
            values = {}
            for row in rows:
                key = tuple(row[k] for k in keys)
                entry = tuple(row[k] for k in hashes)
                assert all(not h or re.fullmatch("[0-9a-f]{64}", h) for h in entry)
                assert values.setdefault(key, entry) == entry, (root, stem, key)
            groups.append(values)
        left, right = groups
        assert left.keys() == right.keys() and len(left) == distinct
        results = []
        for key, x in left.items():
            item = dict(zip(keys, key, strict=True))
            for label, a, b in zip(hashes, x, right[key], strict=True):
                item["a100_" + label] = a
                item["h100_pcie_" + label] = b
                item["match_" + label] = int(a == b) if a and b and empty not in (a, b) else ""
            results.append(item)
        path = temp / (stem + "_hashes.csv")
        write_csv(path, results)
        print(stem, len(results), "positions")
        for field in hashes:
            flags = [r["match_" + field] for r in results]
            print(field, "equal", flags.count(1), "different", flags.count(0), "absent or empty", flags.count(""))
        yield path, path.name


def vision_coverage(a100, h100, temp):
    """Reconcile numeric exclusions with joint replays of real and control inputs."""
    def rows(tables, name, fields, n):
        items = read(tables / ("vtrace_" + name + ".csv"))
        keys = fields.split()
        by_key = {tuple(r[k] for k in keys): r for r in items}
        assert len(by_key) == len(items) == n
        return by_key

    order = "model run dtype batch site pr input"
    a, h = (rows(t, "checks", order, 47184) for t in (a100, h100))
    assert a.keys() == h.keys()
    # A valid real/control pair shares a time event. Each trial that has
    # at least one valid side contributes one event per replay condition.
    counts = {}
    for board, values in (("a100", a), ("h100", h)):
        ready = {k[:-1] for k in values if values[k]["status"] == "ready"}
        counts[board] = Counter(f"vtrace/{k[0]}-{k[1]}" for k in ready)
    logs = [r for r in read(h100.parents[1] / "audit/validity.csv") if r["file"].startswith("vtrace/")]
    assert len(logs) == 54
    assert all(2 * counts[b][r["file"]] == int(r[b + "_n_times"]) for b in counts for r in logs)
    issues = []
    for key in sorted(a):
        if a[key]["status"] == h[key]["status"] == "ready":
            continue
        item = dict(zip(order.split(), key, strict=True))
        for board, source in (("a100", a), ("h100_pcie", h)):
            item[board + "_status"] = source[key]["status"]
        issues.append(item)
    if issues:
        path = temp / "vtrace_exclusions.csv"
        write_csv(path, issues)
        yield path, path.name
    del a, h
    order = "pr op phase input batch dtype model site"
    a, h = (rows(t, "cases", order, 31456) for t in (a100, h100))
    assert a.keys() == h.keys()
    groups = defaultdict(list)
    for key in a:
        assert all(a[key][k] == h[key][k] for k in ("m", "n", "first", "example"))
        groups[key[:5]].append(key)
    output = []
    for group, items in sorted(groups.items()):
        item = dict(zip(order.split()[:5], group, strict=True), positions=len(items))
        for board, source in (("a100", a), ("h100_pcie", h)):
            gate, = {source[k]["gate"] for k in items}
            item[board + "_gate"] = gate
            for tag in ("invalid", "unstable", "loss", "gain"):
                item[board + "_" + tag] = sum(source[k]["label"] == tag for k in items)
            item[board + "_strict_loss"] = sum(source[k]["strict"] == "loss" for k in items)
        for field in ("label", "strict"):
            item["same_loss_" + field] = sum(a[k][field] == h[k][field] == "loss" for k in items)
        output.append(item)
    path = temp / "vtrace_coverage.csv"
    write_csv(path, output)
    print("vtrace", len(logs), "file counts reconciled,", len(issues), "positions excluded on at least one card")
    yield path, path.name


def observations(name, tables):
    # Generate each board's rows in isolation. The original generators always
    # put their own observations in a100_*; rename only at the final join.
    if name == "kernels":
        return [*devices.grid(tables), *devices.grid(tables, True)]
    if name == "review":
        return device_review.grid(tables, read(tables / "frontier_inventory.csv"))
    if name == "models":
        return devices.models(tables)
    if name == "later_models":
        return device_model.later(tables)
    if name == "sequences":
        return device_model.sequences(tables)
    early, later = device_panels.source()
    if name in EXTRA:
        return getattr(device_extra, name)(tables, {**early, **later})
    select = dict(framework=device_panels.fw, neighbors=device_panels.nearby,
                  light=device_panels.light, greedy=device_panels.greedy)
    return select[name](tables, early if name in ("framework", "neighbors") else later)


def generate(name, folder, scratch):
    rows = list(observations(name, folder))
    n = keys.LEDGER[name]
    devices.validate(rows, n)
    write_csv(scratch, rows)
    return keys.template(scratch, n)


def paired(name, a100, h100, temp):
    filename = f"device_{name}.csv"
    header, reference = generate(name, a100, temp / "base" / filename)
    if name in FROZEN:
        stored = keys.template(a100 / filename, keys.LEDGER[name])
        assert stored == (header, reference), (name, "A100 template changed")
        header, reference = stored
    other, actual = generate(name, h100, temp / "local" / filename)
    assert set(header) == set(other) and reference.keys() == actual.keys(), name
    fixed = [c for c in header if not c.startswith("a100_")]
    rename = {c: "h100_pcie_" + c[5:] for c in header if c.startswith("a100_")}
    assert set(rename.values()).isdisjoint(header)
    output = []
    for key, baseline in reference.items():
        measurement = actual[key]
        assert all(baseline[c] == measurement[c] for c in fixed), (name, key)
        for board in (baseline, measurement):
            for c in rename:
                if "ratio" in c and board[c]:
                    value = float(board[c])
                    assert isfinite(value), (name, key, c)
                    if (name, c) == ("later_models", "a100_extra_ratio"):
                        # later_transfer uses the signed contrast 100 * (y - x) / g.
                        assert board["sites"] != "1" or value == 0
                    else:
                        assert value > 0, (name, key, c)
        output.append({**baseline, **{new: measurement[old] for old, new in rename.items()}})
    target = temp / filename
    write_csv(target, output)
    fields, data = keys.read(target)
    assert fields == [*header, *rename.values()] and reference.keys() == data.keys()
    for k, row in data.items():
        assert {col: row[col] for col in header} == reference[k]
        assert all(row[new] == actual[k][old] for old, new in rename.items())
    left = {k for k, t in data.items() if t["a100_valid"] == "1"}
    right = {k for k, t in data.items() if t["h100_pcie_valid"] == "1"}
    print(name, len(data), "valid A100", len(left), "H100 PCIe", len(right),
          "both", len(left & right), flush=True)
    return target, filename


def fixed_gate(folder, temp):
    """Keep the A100 screen fixed, independently of H100 development timings."""
    source = folder / "audit/workloads.csv"
    assert f"{digest(source)}  audit/workloads.csv" in (folder / "FRONTIER_SHA256SUMS").read_text().splitlines()
    design = read(source)
    ledger = {}
    for study in ("kernels", "review"):
        for x in read(temp / f"device_{study}.csv"):
            key = x.get("arm", x.get("frame")), x["url"], x["index"]
            assert key not in ledger
            ledger[key] = x
    assert len(ledger) == len(design) == keys.LEDGER["kernels"] + keys.LEDGER["review"]
    held = []
    for w in design:
        x = ledger.pop((w["frame"], w["url"], w["index"]))
        assert w["dev"] == x["dev"] and w["pr"] == x["pr"]
        for tag, card in (("a100", "a100"), ("h100", "h100_pcie")):
            if w["selected"] == "1":
                assert w[tag + "_admitted"] == x[card + "_admitted"]
            if w[tag + "_in_denominator"] == "1":
                assert w[tag + "_confirmed"] == x[card + "_counted"]
            for n in ("1", "2"):
                ratio = w[tag + "_ratio" + n]
                if ratio and x[card + "_valid"] == "1":
                    assert ratio == x[card + "_ratio" + n]
        if w["a100_in_denominator"] != "1":
            continue
        assert w["selected"] == x["a100_admitted"] == x["a100_valid"] == "1" and w["dev"] == "0"
        row = {c: w[c] for c in ("frame", "identifier", "url", "pr", "op", "index", "phase", "name")}
        row.update(fingerprint=x["fingerprint"], h100_pcie_eligible=w["h100_eligible"],
                   comparable=int(w["h100_eligible"] == x["h100_pcie_valid"] == "1"))
        for card in ("a100", "h100_pcie"):
            for field in ("admitted", "valid", "raw_label", "ratio1", "ratio2"):
                row[card + "_" + field] = x[card + "_" + field]
        held.append(row)
    assert not ledger and len({r["fingerprint"] for r in held}) == len(held)
    common = [r for r in held if r["comparable"]]
    print("A100 gate", len(held), "comparable", len(common), "PRs", len({r["url"] for r in common}))
    for card in ("a100", "h100_pcie"):
        losses = [r for r in common if r[card + "_raw_label"] == "loss"]
        print(card, "losses", len(losses), "PRs", len({r["url"] for r in losses}))
    path = temp / "fixed_a100.csv"
    write_csv(path, held)
    return path, path.name


def published(a100, h100, temp):
    """Pair published examples separately from the developer-input screen."""
    def roster(tables):
        out = {}
        for name, size, gate, count in (("review_panels", 16, "both", "inputs"),
                                        ("fw_published_panels", 11, "paired", "examples")):
            rows = read(tables / (name + ".csv"))
            assert len(rows) == size
            for t in rows:
                assert t["url"] not in out
                out[t["url"]] = dict(pr=t["pr"], phase=t.get("phase", "graph"),
                                     public=t[count], paired=t[gate], speed0=t["speed0"])
        return out

    def holdouts(tables, stem="augment_"):
        rows = [r for r in read(tables / (stem + "inputs.csv")) if r["public"] == "0"]
        cells = {(r["pr"], r["index"]): r for r in rows}
        assert len(cells) == len(rows)
        return cells

    records = []
    starts = {"a100": roster(a100), "h100_pcie": roster(h100)}
    cells = {"a100": holdouts(a100), "h100_pcie": holdouts(h100)}
    frozen = holdouts(h100, "augment_fixed_") if (h100 / "augment_fixed_inputs.csv").exists() else cells["h100_pcie"]
    assert set(frozen) == set(cells["a100"]) and len(frozen) == 17 * 16
    assert starts["a100"].keys() == starts["h100_pcie"].keys()
    for name, label in (("review", "raw_label"), ("framework", "label")):
        path, _ = paired(name, a100, h100, temp)
        for t in read(path):
            if t["url"] not in starts["a100"]:
                continue
            if name == "review" and t["dev"] != "0":
                continue
            if name == "framework" and (t["kind"] != "held" or t["phase"] != "graph"):
                continue
            row = {k: t[k] for k in ("url", "pr", "phase", "index", "fingerprint")}
            key = t["pr"], t["index"]
            for board, panels in starts.items():
                p = panels[t["url"]]
                assert (p["pr"], p["phase"]) == (t["pr"], t["phase"])
                assert (key in cells[board]) == (p["paired"] == "1")
                prefix = board + "_"
                row[prefix + "paired"] = p["paired"]
                row[prefix + "valid"] = t[prefix + "valid"]
                row[prefix + "label"] = t[prefix + label]
                for trial in ("1", "2"):
                    row[prefix + "ratio" + trial] = t[prefix + "ratio" + trial]
                for source in ([cells[board], frozen] if board == "h100_pcie" else [cells[board]]):
                    if key not in source:
                        continue
                    x = source[key]
                    assert row[prefix + "valid"] == "1"
                    assert int(x["loss"]) == (row[prefix + "label"] == "loss")
                    for trial in ("1", "2"):
                        assert x[f"p{trial}_old_med"] == row[prefix + "ratio" + trial]
            records.append(row)
    assert len({r["fingerprint"] for r in records}) == len(records) == 27 * 16
    assert Counter(r["url"] for r in records) == {url: 16 for url in starts["a100"]}
    summaries = []
    for url, meta in starts["a100"].items():
        subset = [r for r in records if r["url"] == url]
        row = dict(url=url, pr=meta["pr"], phase=meta["phase"], public=meta["public"])
        for board, panels in starts.items():
            p = panels[url]
            assert p["public"] == meta["public"]
            valid = sum(r[board + "_valid"] == "1" for r in subset)
            losses = sum(r[board + "_label"] == "loss" for r in subset)
            row.update({board + "_paired": p["paired"], board + "_speed0": p["speed0"],
                        board + "_valid": valid, board + "_losses": losses if valid == 16 else ""})
        summaries.append(row)
    for name, rows in (("published.csv", summaries), ("published_held.csv", records)):
        write_csv(temp / name, rows)
        yield temp / name, name


def tail_order(a100, h100, temp):
    """Recheck the effect of permuting unselected TopK values on each board."""
    from statistics import mean, median
    from experiments.merge.stats import data
    from experiments.merge.tail_order_design import ORDERS, PREP, PRS

    def timings(tables, board):
        inventory = tables / "inventory.csv" if tables == a100 else tables.parents[1] / "audit/inventory.csv"
        logs = {r["job"]: r["file_sha"] for r in read(inventory) if r["arm"] == "tail_order"}
        assert set(logs) == {f"{p}-{i}" for p in PRS for i in range(3)}
        out = {}
        for job, expected in logs.items():
            path = tables.parent / "tail_order" / (job + ".jsonl.gz")
            assert digest(path) == expected
            raw = data(path)
            assert raw[0]["gpu"] == board
            for t in raw:
                if t["kind"] == "time":
                    key = t["index"], t["phase"], t["run"]
                    assert key not in out and len(t["order"]) == 31
                    out[key] = t
        return out

    def check(summary, runs, order):
        stable = True
        limits, points = [], []
        for t in runs[1:]:
            old, aa, new = (t["samples"][order + "_" + v] for v in ("old", "aa", "new"))
            assert len(old) == len(aa) == len(new) == 31
            control = median(y / x for x, y in zip(old, aa))
            stable &= 1 / 1.05 <= control <= 1.05 or abs(median(y - x for x, y in zip(old, aa))) < 2
            for ref in (old, aa):
                z = sorted(y / x for x, y in zip(ref, new))
                limits.append(z)
            points.append(limits[-2][15])
        assert float(summary[order + "_ratio"]) == mean(points)
        for field, rank in (("label", 11), ("strict", 3)):
            low = min(v[rank - 1] for v in limits)
            high = max(v[-rank] for v in limits)
            verdict = ("unstable" if not stable else "loss" if low > 1.2 else
                       "gain" if high < 1 / 1.1 else "other")
            assert summary[order + "_" + field] == verdict

    def index(tables, name, fields, count):
        t = read(tables / ("tail_order_" + name + ".csv"))
        result = {tuple(r[k] for k in fields): r for r in t}
        assert len(t) == len(result) == count
        return result

    ca, ch = (index(t, "checks", ("index", "run"), 1716) for t in (a100, h100))
    assert ca.keys() == ch.keys()
    for key in ca:
        assert all(ca[key][k] == ch[key][k] for k in ("pr", "pos", "m", "n", "k", "expected", "values", *ORDERS))
    left, right = (index(t, "effects", ("index", "phase"), 1144) for t in (a100, h100))
    assert left.keys() == right.keys()
    a = timings(a100, "NVIDIA A100-SXM4-40GB")
    h = timings(h100, "NVIDIA H100 PCIe")
    result = []
    for (i, phase), original in left.items():
        local = right[i, phase]
        tags = ("pr", "index", "core", "primary", "m", "n", "k", "phase")
        assert phase in PREP and all(original[k] == local[k] for k in tags)
        row = {k: original[k] for k in tags}
        keys_ = [(int(i), phase, r) for r in range(3)]
        row["matching_orders"] = sum(k in a and k in h and a[k]["order"] == h[k]["order"] for k in keys_)
        for name, summary, raw in (("a100", original, a), ("h100_pcie", local, h)):
            if summary["valid"] == "1":
                for order in ORDERS:
                    check(summary, [raw[k] for k in keys_], order)
                for field, label in (("flip", "label"), ("strict_flip", "strict")):
                    both = {"loss", "gain"} <= {summary[o + "_" + label] for o in ORDERS}
                    assert int(summary[field]) == both
            for suffix in ("valid", "flip", "strict_flip", "risk_orders", "fast_orders",
                           "rise_ratio", "fall_ratio", "mix_ratio", "half_ratio"):
                row[name + "_" + suffix] = summary[suffix]
        result.append(row)
    path = temp / "tail_order.csv"
    write_csv(path, result)
    print("tail_order", len(ca), "matched input sets and", sum(t["matching_orders"] for t in result),
          "matching timing orders")
    return path, path.name


def transport(a100, h100, temp):
    """Keep the original 11 selected inputs and both local signal sets visible."""
    from experiments.merge.transport_design import GRIDS, TASK

    def indexed(rows):
        d = {(int(t["id"]), int(t["index"])): t for t in rows}
        assert len(d) == len(rows) == 71
        assert {i: sum(j == i for j, _ in d) for i in TASK} == GRIDS
        return d

    paired_rows = {}
    for board, folder in (("a100", a100), ("h100_pcie", h100)):
        initial = indexed([t for t in read(folder / "pairs.csv")
                           if t["study"] == "cohort" and int(t["id"]) in TASK])
        matched = indexed(read(folder / "transport_cases.csv"))
        bounds = indexed(read(folder / "transport_bounds.csv"))
        cards = {int(t["identifier"]): t for t in read(folder / "change_index.csv")
                 if t["frame"] == "A" and int(t["identifier"]) in TASK}
        panel = {int(t["id"]): t for t in read(folder / "transport_prs.csv")}
        assert initial.keys() == matched.keys() == bounds.keys()
        assert panel.keys() == cards.keys() == TASK.keys()
        for key, t in sorted(matched.items()):
            i, j = key
            q, b, p = initial[key], bounds[key], panel[i]
            identity = {f: t[f] for f in ("id", "pr", "index", "name", "dev", "old", "new")}
            assert int(t["pr"]) == TASK[i] == int(cards[i]["pr"]) == int(p["pr"])
            assert all(q[f] == b[f] == t[f] for f in ("name", "dev"))
            assert all(p[f] == t[f] for f in ("old", "new"))
            row = paired_rows.setdefault(key, dict(identity))
            assert all(row[f] == v for f, v in identity.items())
            signal = int(q["valid"] == "1" and q["dev"] == "0" and min(float(q["lo1"]), float(q["lo2"])) > 1.20)
            assert int(t["signal"]) == int(b["signal"]) == signal
            assert int(t["both_loss"]) == int(t["git_loss"]) * int(t["task_loss"])
            assert int(b["replicated"]) == signal * int(b["task_loss"]) * int(b["git_loss"])
            for field in ("signal", "valid", "stable", "origins_equal", "primary_lo",
                          "task_lo", "git_lo", "task_loss", "git_loss", "both_loss"):
                row[board + "_" + field] = t[field]
            row[board + "_admitted"] = cards[i]["admitted"]
            row[board + "_confirmed"] = signal * int(cards[i]["admitted"])
            row[board + "_both_screens"] = int(p["task_admit"]) * int(p["git_admit"])
            row[board + "_both_bounds"] = int(b["task_loss"]) * int(b["git_loss"])
    rows = list(paired_rows.values())
    fixed = [t for t in rows if t["a100_confirmed"]]
    assert len(fixed) == 11 and len({t["id"] for t in fixed}) == 6
    for board in ("a100", "h100_pcie"):
        totals = {k: sum(int(t[board + "_" + k]) for t in fixed)
                  for k in ("signal", "confirmed", "valid", "task_loss", "git_loss", "both_loss", "both_bounds")}
        print(board, "on the original 11", totals)
    path = temp / "transport.csv"
    write_csv(path, rows)
    return path, path.name


PANELS = FROZEN + EXTRA + tuple(INPUTS) + ("transport", "flash_tiles", "published", "tail_order", "traffic")


def reports(panels, folder, temp):
    """Generate cross-device tables from a specified, already verified H100 snapshot."""
    assert panels and set(panels) <= set(PANELS) and len(set(panels)) == len(panels)
    old = REPO / "experiments/merge/results/tables"
    new = folder / "results/tables"
    files = []
    for name in panels:
        if name in INPUTS:
            files.extend(compare_hashes(name, old, new, temp))
            if name == "vtrace":
                files.extend(vision_coverage(old, new, temp))
        elif name == "published":
            files.extend(published(old, new, temp))
        elif name == "tail_order":
            files.append(tail_order(old, new, temp))
        elif name == "transport":
            files.append(transport(old, new, temp))
        elif name == "flash_tiles":
            from flash_compare import flash_tiles
            files.append(flash_tiles(old, new, temp))
        elif name == "traffic":
            from traffic_pairs import traffic
            files.extend(traffic(old, new, temp))
        else:
            files.append(paired(name, old, new, temp))
    if {"kernels", "review"} <= set(panels):
        files.append(fixed_gate(folder, temp))
    return files


def main():
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="+", choices=PANELS)
    args = parser.parse_args()
    assert len(set(args.panels)) == len(args.panels)
    folder = BASE / "merge"
    new = folder / "results/tables"
    with TemporaryDirectory(prefix="h100-device-") as temp:
        with snapshot_lock():
            expected = {}
            for manifest in folder.glob("TABLES-*.sha256"):
                for line in manifest.read_text().splitlines():
                    checksum, rel = line.split("  ", 1)
                    path = folder / rel
                    assert expected.setdefault(path, checksum) == checksum
            assert expected == {p: digest(p) for p in new.rglob("*") if p.is_file()}
            files = reports(args.panels, folder, Path(temp))
        with snapshot_lock(write=True):
            publish(folder / "device", files, "SHA256SUMS-" + "-".join(args.panels))


if __name__ == "__main__":
    main()
