"""Check input identity across GPU runs without regenerating or replacing data."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from archive import BASE, REPO, ROOT, RUN, digest, publish
from comparison import read
from progress import snapshot_lock, write


PANELS = ("ort", "aten", "lanes", "lm", "framework", "properties", "geometry",
          "fw_dispatch", "bounds", "burst", "soft", "rollback", "traffic", "proposals",
          "guard", "mix", "mix_decode", "coat")
REVIEW = {"J": ("ort", ("prefix",)), "K": ("aten", ("x", "weight", "bias")),
          "L": ("lanes", ("source",)), "M": ("lm", ("immutable",))}


def cases(path, board, expected):
    assert digest(path) == expected, path
    records = []
    with gzip.open(path, "rt") as stream:
        first = json.loads(next(stream))
        assert first["kind"] == "env" and first["gpu"] == board
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "case":
                records.append((row, {}))
            elif row["kind"] in ("setup", "invalid"):
                case, info = records[-1]
                assert all(row.get(k) == case.get(k) for k in ("run", "index", "pr"))
                if row["kind"] == "setup":
                    assert "setup" not in info
                    info["setup"] = row
                if "input_prefix" in row:
                    info["prefix"] = row["input_prefix"]
    assert row["kind"] == "done" and records, path
    return records


def fingerprints(panel, case, info):
    """Keep complete input hashes, prefixes and reference outputs separate."""
    setup = info.get("setup", {})
    hashes = dict(prefix=info.get("prefix", ""))
    if panel == "aten":
        assert len(case["hashes"]) == 3
        hashes.update(zip(("x", "weight", "bias"), case["hashes"]))
    elif panel == "lanes":
        hashes["source"] = case["meta"]["source"]
    elif panel == "lm":
        hashes["immutable"] = case["meta"]["input"]
    elif panel == "fw_dispatch":
        hashes["x"] = setup["digest"]
    elif panel == "geometry":
        fields = setup["matched"]
        assert set(fields) == ({"x", "ids", "y"} if case["params"]["panel"] == "common" else set())
        hashes.update(x_fp32=fields.get("x", ""), indices=fields.get("ids", ""),
                      reference_fp32=fields.get("y", ""))
    elif panel == "bounds":
        hashes.update(flat=case["flat"], reference=case["ref"])
    elif panel == "soft":
        hashes["source"] = case["source"]
    elif panel == "rollback":
        # The Tile runner records a reference output for scale/align cases only.
        hashes["reference"] = setup.get("output_digest", "")
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values() if h)
    return hashes


def traffic(left, right, folder):
    """Pair the traffic requests. A matching input digest does not include the KV cache."""
    from experiments.merge.traffic_check import numerical
    from experiments.merge.traffic_design import BLOCKS, order, params, seed

    assert len(left) == 12
    rows = []
    for name in sorted(left):
        phase, model, run = name.split("-")
        run = int(run)
        plan = order(model, run, phase, False)
        q = params(model)
        counts = Counter()
        invalid = []
        files = []
        for base, index in ((REPO / "experiments/merge", left), (folder, right)):
            p = base / "results/traffic" / (name + ".jsonl.gz")
            assert digest(p) == index[name]
            files.append(p)
        with gzip.open(files[0], "rt") as old, gzip.open(files[1], "rt") as new:
            def pair():
                return json.loads(next(old)), json.loads(next(new))
            a, b = pair()
            assert a["gpu"] == "NVIDIA A100-SXM4-40GB" and b["gpu"] == "NVIDIA H100 PCIe"
            assert a["seed"] == b["seed"] == seed(model, run, phase)
            x, y = pair()
            fields = set(x) - {"s", "cache", "first"}
            assert x.keys() == y.keys() and all(x[k] == y[k] for k in fields)
            assert x["kind"] == "configuration" and x["ncases"] == len(plan)
            for _ in range(4):
                assert all(r["kind"] == "setup" for r in pair())
            failed = [[], []]
            for pos, request in enumerate(plan):
                checks, times, replays = pair(), pair(), pair()
                assert times[0]["order"] == times[1]["order"] and len(times[0]["order"]) == BLOCKS[phase]
                for key in ("inputs", "reference"):
                    counts[key] += checks[0][key] == checks[1][key]
                for i, (t, v, end) in enumerate(zip(checks, times, replays, strict=True)):
                    assert t["index"] == v["index"] == end["index"] == pos and t["request"] == request
                    assert v["kind"] == "time" and v["phase"] == phase
                    numerical(t, end, q, phase)
                    if not end["valid"]:
                        failed[i].append(pos)
                        invalid.append(dict(board=("a100", "h100")[i], index=pos, n=request["n"],
                                            invalid_arms=sorted(k for k, z in end["decisions"].items()
                                                                if not z["valid"])))
            for r, positions in zip(pair(), failed, strict=True):
                assert r["kind"] == "complete" and r["invalid"] == positions
            assert all(r["kind"] == "done" for r in pair()) and not old.read() and not new.read()
        rows.append(dict(job=name, seed=a["seed"], requests=len(plan), match_input=counts["inputs"],
                         match_reference=counts["reference"], match_cache=int(x["cache"] == y["cache"]),
                         match_first=int(x["first"] == y["first"]), a100_invalid=len(failed[0]),
                         h100_invalid=len(failed[1]), failures=json.dumps(invalid, separators=(",", ":")),
                         a100_sha256=left[name], h100_sha256=right[name]))
    print("traffic", sum(r["requests"] for r in rows), "matched requests and orders",
          sum(r["match_input"] for r in rows), "matching input digests", flush=True)
    return rows


def proposals(left, right, folder):
    """Separate detector images, generated RPN scores and final predictions."""
    from experiments.merge.proposal_check import parse
    from experiments.merge.proposal_design import CASES, LEVELS
    from experiments.merge.stats import data

    assert set(left) == set(right) == {f"{g}-{i}" for g in CASES for i in range(3)}
    rows = []
    for name in sorted(left):
        group, trial = name.rsplit("-", 1)
        results = []
        for root, board, digest_map in ((REPO / "experiments/merge/results", "NVIDIA A100-SXM4-40GB", left),
                                        (folder / "results", "NVIDIA H100 PCIe", right)):
            path = root / "proposals" / (name + ".jsonl.gz")
            assert digest(path) == digest_map[name]
            raw = data(path)
            assert raw[0]["gpu"] == board
            observations = list(parse(group, int(trial), root=root))
            order = [(t["pos"], t.get("scope"), t["phase"], t["order"]) for t in raw if t["kind"] == "time"]
            assert len(observations) == 36 and len(order) == 36 * (2 * LEVELS[CASES[group][0]] + 3)
            results.append((raw[0]["seed"], raw[1]["weights"], order, observations))
        a, b = results
        assert a[:3] == b[:3], name
        for (x, xl, _, _), (y, yl, _, _) in zip(a[3], b[3], strict=True):
            keys = ("model", "mode", "run", "pos", "slot", "setting", "cap", "image_id", "levels", "precision")
            assert all(x[k] == y[k] for k in keys)
            row = dict(job=name, seed=a[0], **{k: x[k] for k in keys})
            row["matching_score_levels"] = 0
            for (u, _, _), (v, _, _) in zip(xl, yl, strict=True):
                assert all(u[k] == v[k] for k in ("level", "n", "k", "offset", "step", "mod16", "dtype"))
                row["matching_score_levels"] += u["score"] == v["score"]
            for key in ("image", "scores", "native", "parent"):
                row["a100_" + key] = x[key]
                row["h100_" + key] = y[key]
                row["match_" + key] = int(x[key] == y[key])
            for key in ("indices_new", "exact_new"):
                row["a100_" + key] = x[key]
                row["h100_" + key] = y[key]
            rows.append(row)
    assert len(rows) == len({(r["job"], r["pos"]) for r in rows}) == 648
    assert sum(r["levels"] for r in rows) == 2808
    print("proposals", len(rows), "requests with aligned image IDs, level geometry and timing orders")
    print({k: sum(t[k] for t in rows) for k in rows[0] if k.startswith(("match_", "matching_"))})
    return rows


def matched_logs(panel, name, left, right, seed, folder):
    from experiments.merge.stats import data

    for root, board, index in ((REPO / "experiments/merge/results", "NVIDIA A100-SXM4-40GB", left),
                               (folder / "results", "NVIDIA H100 PCIe", right)):
        path = root / panel / (name + ".jsonl.gz")
        assert digest(path) == index[name], path
        raw = data(path)
        assert raw[0]["gpu"] == board and raw[0]["seed"] == seed
        assert raw[1]["kind"] == "configuration" and not raw[1]["smoke"] and raw[-1]["kind"] == "done"
        yield raw


def guard(left, right, folder):
    """Compare the complete input tensors, including the U-Net noise and diagnostic crops."""
    from experiments.merge.guard_design import MODELS, inputs, order, requests, seed

    assert set(left) == {f"{key}-{r}" for key in MODELS for r in range(3)}
    rows = []
    for name in sorted(left):
        key, run = name.rsplit("-", 1)
        r = int(run)
        ledger = inputs(key, r)
        a, h = matched_logs("guard", name, left, right, seed(key, r), folder)
        assert a[1]["source"] == h[1]["source"]
        def events(log):
            return [(t["position"], t["index"], t["phase"], t.get("slot"), t.get("request"), t["order"])
                    for t in log if t["kind"] == "time"]
        assert events(a) == events(h), name
        expected = [(p, q["index"], j) for p, q in enumerate(order(key, r)) for j in requests(q, r)]
        for log in (a, h):
            outputs = [v for v in log if v["kind"] == "output"]
            assert [(v["position"], v["index"], v["request"]) for v in outputs] == expected
            assert all(v["model"] == key and v["run"] == r and
                       v["source"] == ledger[v["index"], v["request"]]["sha"] for v in outputs)
        rows.extend(dict(job=name, seed=seed(key, r), position=p, **ledger[i, j]) for p, i, j in expected)
    assert len(rows) == len({(r["job"], r["index"], r["request"]) for r in rows}) == 420
    print("guard", len(rows), "requests with matched source, input tensor and timing order")
    return rows


def mixtures(panel, left, right, folder):
    """Pair resident inputs and both endpoints using slot IDs, independent of capture order."""
    from experiments.merge import mix_design, mix_decode_design

    plan = mix_design if panel == "mix" else mix_decode_design
    assert set(left) == {f"{key}-{r}" for key in plan.MODELS for r in range(3)}
    rows = []
    for name in sorted(left):
        key, run = name.rsplit("-", 1)
        r = int(run)
        devices = []
        for log in matched_logs(panel, name, left, right, plan.seed(key, r), folder):
            settings = log[1]
            groups = plan.order(key, r)
            assert settings["group_order"] == groups and settings["axis"] == plan.AXIS[key]
            assert tuple(settings["values"]) == plan.VALUES[key]
            resident = [v for v in log if v["kind"] == "resident"]
            assert [v["group"] for v in resident] == groups
            actual = [v for v in log if v["kind"] == "time"]
            schedule = [(g, t) for g in groups for t in plan.trials(key, r, g)]
            assert len(actual) == len(schedule) == 448
            for v, (g, t) in zip(actual, schedule, strict=True):
                assert v["group"] == g and v["run"] == r and v["model"] == key
                assert all(v[k] == value for k, value in t.items())
            data = {}
            for v in resident:
                state = {(z["slot"], z["endpoint"]):z["sha"] for z in v["data"]}
                assert len(v["inputs"]) == 8 and len(state) == len(v["data"]) == 16
                for i, x in enumerate(v["inputs"]):
                    values = (x, state[i, 0], state[i, 1])
                    assert all(re.fullmatch("[0-9a-f]{64}", value) for value in values)
                    data[v["group"], i] = values
            assert len(data) == len({x for x, _, _ in data.values()}) == 32
            devices.append(data)
        a, h = devices
        assert a.keys() == h.keys()
        for g, i in sorted(a):
            row = dict(job=name, seed=plan.seed(key, r), model=key, run=r, group=g, slot=i, pr=plan.PR[key])
            for field, x, y in zip(("input", "endpoint0", "endpoint1"), a[g, i], h[g, i], strict=True):
                row["a100_" + field] = x
                row["h100_" + field] = y
                row["match_" + field] = int(x == y)
            rows.append(row)
    print(panel, len(rows), "slots", {k:sum(v[k] for v in rows) for k in rows[0] if k.startswith("match_")})
    return rows


def coat(left, right, folder):
    """Pair each image batch and each native Softmax input once, across both layouts."""
    from experiments.merge.coat_design import MODELS, ROUNDS, REPS, images, seed

    def trial(path, board, expected, model, run):
        assert digest(path) == expected, path
        with gzip.open(path) as stream:
            env, config = json.loads(next(stream)), json.loads(next(stream))
            assert env["gpu"] == board and env["seed"] == seed(model, run)
            assert config["model"] == model and config["run"] == run and not config["smoke"]
            assert config["ids"] == images(run)
            inputs, order = {}, {}
            for item in map(json.loads, stream):
                if item["kind"] not in ("key", "matched", "time"):
                    continue
                local = "site" in item
                idx = item["site"] if local else item["request"]
                key = item["dtype"], item["batch"], local, idx
                if item["kind"] == "time":
                    order[key].append(tuple(item[k] for k in ("phase", "inner", "prep", "order")))
                else:
                    assert key not in inputs and (item["kind"] == "key") == local
                    inputs[key] = item
                    order[key] = []
            assert item["kind"] == "done"
        return config, inputs, order

    rows = []
    assert set(left) == {f"{m}-{r}" for m in MODELS for r in ROUNDS}
    for name in sorted(left):
        model, suffix = name.rsplit("-", 1)
        run = int(suffix)
        rel = Path("results/coat") / (name + ".jsonl.gz")
        a, old, plan = trial(REPO / "experiments/merge" / rel, "NVIDIA A100-SXM4-40GB", left[name], model, run)
        h, new, actual = trial(folder / rel, "NVIDIA H100 PCIe", right[name], model, run)
        for field in ("pr", "weights", "corpus", "cfg", "calls", "timm", "ids"):
            assert a[field] == h[field], (name, field)
        assert list(old) == list(new)
        for key, x in old.items():
            dtype, batch, local, idx = key
            y = new[key]
            assert all(x.get(k) == y.get(k) for k in ("source", "shape", "stride"))
            phases = {"bare", "packed"} if local else {"model"}
            assert len(plan[key]) == len(phases) and {p[0] for p in plan[key]} == phases
            assert plan[key] == actual[key], (name, key)
            request = 0 if local else idx
            row = dict(job=name, model=model, run=run, seed=seed(model, run), dtype=dtype, batch=batch,
                       kind=x["kind"], site=idx if local else "", source=x.get("source", ""),
                       request=request, images=" ".join(map(str, a["ids"][request][:batch])),
                       matched_blocks=sum(len(p[3]) for p in plan[key]))
            for label, field in (("input", "sha" if local else "x"), ("native", "native")):
                u, v = x.get(field, ""), y.get(field, "")
                if label == "input" or not local:
                    assert all(re.fullmatch("[0-9a-f]{64}", value) for value in (u, v))
                row["a100_" + label] = u
                row["h100_" + label] = v
                row["match_" + label] = int(u == v) if u and v else ""
            rows.append(row)
    assert Counter(t["kind"] for t in rows) == {"matched": len(left)*4*REPS, "key": 86*4*len(ROUNDS)}
    for kind in ("matched", "key"):
        group = [r for r in rows if r["kind"] == kind]
        print("CoaT", kind, len(group), "matched blocks", sum(r["matched_blocks"] for r in group),
              "same inputs", sum(r["match_input"] for r in group))
    return rows


def compare(panel, a100, h100, folder):
    def inventory(rows):
        selected = [r for r in rows if r["arm"] == panel]
        files = {r["job"]: r["file_sha"] for r in selected}
        assert files and len(files) == len(selected)
        return files

    left, right = inventory(a100), inventory(h100)
    assert left.keys() == right.keys(), (panel, "incomplete coverage")
    if panel == "traffic":
        return traffic(left, right, folder)
    if panel == "proposals":
        return proposals(left, right, folder)
    if panel == "guard":
        return guard(left, right, folder)
    if panel in ("mix", "mix_decode"):
        return mixtures(panel, left, right, folder)
    if panel == "coat":
        return coat(left, right, folder)
    output = []
    for job in sorted(left):
        path = Path("results") / panel / (job + ".jsonl.gz")
        old = cases(REPO / "experiments/merge" / path, "NVIDIA A100-SXM4-40GB", left[job])
        new = cases(folder / path, "NVIDIA H100 PCIe", right[job])
        for (a, u), (h, v) in zip(old, new, strict=True):
            keys = ("pr", "run", "part", "pos", "position", "index", "params", "input_seed", "draw", "data_seed")
            assert all(a.get(k) == h.get(k) for k in keys), (panel, job, a["index"])
            seed, = (a[k] for k in ("input_seed", "draw", "data_seed") if k in a)
            position, = (a[k] for k in ("pos", "position") if k in a)
            args = json.dumps(a["params"], sort_keys=True, allow_nan=False, separators=(",", ":"))
            entry = dict(panel=panel, job=job, pr=a.get("pr", ""), run=a["run"], position=position,
                         index=a["index"], seed=seed, params_sha256=sha256(args.encode()).hexdigest())
            if panel == "fw_dispatch":
                q = a["params"]
                entry["x_elements"] = q["m"] * q["n"] * q["inner"]
            x, y = fingerprints(panel, a, u), fingerprints(panel, h, v)
            assert x.keys() == y.keys()
            for key in x:
                entry["a100_" + key] = x[key]
                entry["h100_" + key] = y[key]
                entry["match_" + key] = int(x[key] == y[key]) if x[key] and y[key] else ""
            output.append(entry)
    assert len({(r["job"], r["position"]) for r in output}) == len(output)
    print(panel, len(output), "matched cases, positions and seeds", flush=True)
    for field in output[0]:
        if field.startswith("match_"):
            tally = Counter(t[field] for t in output)
            if tally[""] != len(output):
                print(field, "equal", tally[1], "different", tally[0], "unrecorded", tally[""], flush=True)
    return output


def review(directory, root):
    """Expose digest coverage on the held rows, keeping the original gates."""
    assert f"{digest(root/'audit/workloads.csv')}  audit/workloads.csv" in (
        root / "FRONTIER_SHA256SUMS").read_text().splitlines()
    index = {}
    for frame, (panel, fields) in REVIEW.items():
        for r in read(directory / (panel + ".csv")):
            key = frame, r["pr"], r["index"], r["run"]
            assert key not in index
            flags = [r["match_" + field] for field in fields]
            index[key] = ("0" if "0" in flags else "" if "" in flags else "1")
    result = []
    for t in read(root / "audit/workloads.csv"):
        frame = t["frame"]
        if frame not in REVIEW:
            continue
        row = {k: t[k] for k in ("frame", "url", "pr", "index", "phase", "dev", "selected",
                                 "both_in_denominator", "a100_confirmed", "h100_confirmed")}
        panel, fields = REVIEW[frame]
        row.update(panel=panel, scope="|".join(fields))
        marks = [index[frame, t["pr"], t["index"], str(n)] for n in range(3)]
        row.update({f"match{n}": value for n, value in enumerate(marks)})
        row["match_all_runs"] = "0" if "0" in marks else "" if "" in marks else "1"
        result.append(row)
    assert len(result) == len({(r["frame"], r["pr"], r["index"]) for r in result}) == 731
    return result


def reports(panels, folder, temp):
    """Generate input comparisons using the raw files indexed in this H100 snapshot."""
    assert panels and set(panels) <= set(PANELS) and len(set(panels)) == len(panels)
    a100 = read(REPO / "experiments/merge/results/tables/inventory.csv")
    h100 = read(folder / "audit/inventory.csv")
    files = []
    for panel in panels:
        path = temp / (panel + ".csv")
        write(path, compare(panel, a100, h100, folder))
        files.append((path, path.name))
    if {panel for panel, fields in REVIEW.values()} <= set(panels):
        path = temp / "review_cells.csv"
        write(path, review(temp, folder))
        files.append((path, path.name))
    return files


def main():
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panels", choices=PANELS, nargs="+")
    args = parser.parse_args()
    assert len(set(args.panels)) == len(args.panels)
    folder = BASE / "merge"
    with TemporaryDirectory(prefix="h100-pairs-") as temp:
        with snapshot_lock():
            files = reports(args.panels, folder, Path(temp))
        with snapshot_lock(write=True):
            publish(folder / "audit/inputs", files, "SHA256SUMS-" + "-".join(args.panels))


if __name__ == "__main__":
    main()
