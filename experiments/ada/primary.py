"""Recalculate primary effects from raw records, with A100 cross-checks and paired device tables.

Runs without CUDA or NumPy. Only identities and assignments come from the
workload manifest. No A100 outcome is used for the Ada eligibility or own gate.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import json
from math import isclose, isfinite, prod
from pathlib import Path
import re
from statistics import median

from experiments.merge.recheck import exact_rank, joint_rank

BASE = Path(__file__).resolve().parents[1] / "merge" / "results"
PREVIOUS = BASE / "tables"
HERE = Path(__file__).resolve().parent
BOARD = "rtx6000_ada_"
ARMS = dict(zip("ABCDEFIJKLM", "cohort history dispatch lineage native replication ggml ort aten lanes lm".split()))
PROBES = dict(zip("BCDEF", "preflight check_dispatch check_lineage check_native check_replication".split()))
EXCLUDED = {("B", "1174"): "rejected_reference", ("I", "18930"): "withdrawn"}
IDENTITY = ("frame", "identifier", "url", "pr", "op", "selected", "index", "dev",
            "phase", "stratum", "parameters", "name", "plan")
ROUNDS = range(3)
N = 31
LOW = exact_rank(N)
JOINT = joint_rank(N, 4 * 2170)
ASSIGN = ("confirmed", "plus2", "joint", "joint2")
FIELDS = ("old_us", "new_us", "ratio", "lo", "hi", "delta", "delta_lo", "joint_lo", "joint_hi", "joint_delta_lo")
assert (LOW, JOINT) == (11, 4)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    assert keys
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        csvout = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(rows)


def series(frame, identifier, run):
    stem = "ort" if frame == "J" else identifier
    return f"{ARMS[frame]}/{stem}-{run}.jsonl.gz"


@lru_cache(maxsize=8)
def contents(path):
    records = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        start = json.loads(next(f))
        assert start["kind"] == "env"
        last = start
        for line in f:
            event = json.loads(line)
            assert last["kind"] != "done" and last["s"] <= event["s"], path
            assert not event.get("smoke")
            last = event
            if "index" in event:
                key = str(event.get("pr", event.get("id"))), str(event["index"])
                records[key].append(event)
    assert last["kind"] == "done", path
    return start, records


def numbers(event):
    samples = event["samples"]
    assert {"old", "new"} <= samples.keys()
    assert all(len(v) == N and all(isfinite(t) and t > 0 for t in v) for v in samples.values())
    assert len(event["order"]) == N and all(sorted(order) == sorted(samples) for order in event["order"])
    old, new = samples["old"], samples["new"]
    ratios = sorted(b / a for a, b in zip(old, new, strict=True))
    deltas = sorted(b - a for a, b in zip(old, new, strict=True))
    return dict(old_us=median(old), new_us=median(new), ratio=median(ratios),
                lo=ratios[LOW - 1], hi=ratios[-LOW], delta=median(deltas), delta_lo=deltas[LOW - 1],
                joint_lo=ratios[JOINT - 1], joint_hi=ratios[-JOINT], joint_delta_lo=deltas[JOINT - 1])


def judge(frame, a, b):
    # The two original studies differ at equality on the gain boundary.
    worst = max(a["hi"], b["hi"])
    gain = worst <= 1 / 1.1 if frame in "ABCDEF" else worst < 1 / 1.1
    loss = min(a["lo"], b["lo"]) > 1.2
    joint = min(a["joint_lo"], b["joint_lo"]) > 1.2
    return dict(raw_label="loss" if loss else "gain" if gain else "other",
                confirmed=int(loss), plus2=int(loss and min(a["delta_lo"], b["delta_lo"]) > 2),
                joint=int(joint), joint2=int(joint and min(a["joint_delta_lo"], b["joint_delta_lo"]) > 2))


def screen(ratios):
    assert ratios and all(isfinite(x) and x > 0 for x in ratios)
    speed = prod(1 / x for x in ratios) ** (1 / len(ratios))
    return speed, int(speed >= 1.10 and max(ratios) <= 1.20)


def probe_status(items):
    event, = [t for t in items if t["kind"] in ("probe", "failed")]
    if event["kind"] == "failed" or event.get("errors"):
        return "probe_error"
    if not event["valid"]:
        return "probe_numeric"
    assert len(event["checks"]) == 1 and event["checks"][0]["passed"]
    return "ok"


def shortfalls(event):
    if event["kind"] == "unavailable":
        assert not event["valid"] and event["arms"]
        for arm, reason in event["arms"].items():
            assert reason["resource"] == "shared memory"
            yield arm, reason["required"], reason["limit"]
    elif event["kind"] == "failed":
        match = re.search(r"OutOfResources: .*shared memory, Required: (\d+), Hardware limit: (\d+)", event["error"])
        if match:
            yield "unspecified", *map(int, match.groups())


def failures(cells, raw):
    for key, row in cells.items():
        if row["valid"]:
            continue
        info = {k: row[k] for k in ("frame", "identifier", "index", "pr", "url", "name", "dev", "status")}
        if "log0" not in row:
            if row.get("probe"):
                info["file"] = f'{PROBES[key[0]]}/{key[1]}-0.jsonl.gz'
            yield info
        for run in ROUNDS:
            status = row.get(f"status{run}")
            if not status or status == "ok":
                continue
            name = row[f"log{run}"]
            base = dict(info, file=name, run=run, reason=status)
            if status == "resource":
                env, events = contents(raw / name)
                reasons = [r for q in events[key[1:]] for r in shortfalls(q)]
                assert reasons
                for arm, requested, limit in reasons:
                    assert requested > limit == env["board"]["optin_shared_bytes"]
                    yield dict(base, arm=arm, required_bytes=requested, limit_bytes=limit)
            else:
                yield base


def trial(frame, index, events, run, phase):
    assert all(str(x["index"]) == index and x["run"] == run for x in events)
    if any(x["kind"] == "unavailable" for x in events):
        assert not any(x["kind"] == "time" for x in events)
        return "resource", None
    if any(x["kind"] == "failed" for x in events):
        if any(list(shortfalls(x)) for x in events):
            assert not any(x["kind"] == "time" for x in events)
            return "resource", None
        return "execution", None
    times = [x for x in events if x["kind"] == "time" and phase in ("original", x["phase"])]
    if frame in "ABCDEF":
        t, = times
        checks = t["checks"] + t.get("baseline_checks", [])
        assert len(t["checks"]) == 10 and t["valid"] == all(c["passed"] for c in checks)
        if not t["valid"]:
            return "numeric", None
        for check in checks:
            if "checks" in check:
                assert set(check["checks"]) == {"old", "new", "pair"}
                assert all(z["passed"] for z in check["checks"].values())
    else:
        receipts = [x for x in events if x["kind"] in ("reference", "check")]
        assert receipts and events[-1]["kind"] in ("invalid", "finish")
        ok = all(c["valid"] for c in receipts)
        assert ok == bool(events[-1].get("valid", False))
        if not ok:
            return "numeric", None
        t, = times
        assert "aa" in t["samples"] and t["inner"] == 1 and t["prep"] == "evict"
        stages = [x["stage"] for x in receipts if x["kind"] == "check"]
        assert stages[0] == "initial" and phase in stages
        if phase == "graph":
            assert "capture" in stages or "captured" in stages
    return "ok", numbers(t)


def score_row(q, raw, historical=False, partial=False):
    frame, key, index = q["frame"], q["identifier"], q["index"]
    result = {k: q[k] for k in IDENTITY}
    result.update(valid=0, raw_label="missing")
    if (frame, key) in EXCLUDED:
        reason = EXCLUDED[frame, key]
        if reason == "withdrawn":
            result["raw_label"] = reason
        result["status"] = reason
        if not historical:
            assert not any((raw / series(frame, key, r)).exists() for r in ROUNDS)
            if frame in PROBES:
                assert not (raw / PROBES[frame] / f"{key}-0.jsonl.gz").exists()
        return result
    boards = set()
    if frame in PROBES:
        path = raw / PROBES[frame] / f"{key}-0.jsonl.gz"
        if partial and not path.exists():
            return dict(result, status="pending")
        env, records = contents(path)
        boards.add(env.get("board", {}).get("uuid"))
        result["probe"] = probe_status(records[key, index])
        if result["probe"] != "ok":
            result["status"] = result["probe"]
            return result
    data = []
    for r in ROUNDS:
        name = series(frame, key, r)
        path = raw / name
        if partial and not path.exists():
            return dict(result, status="pending")
        env, records = contents(path)
        boards.add(env.get("board", {}).get("uuid"))
        assert env["gpu"] == ("NVIDIA A100-SXM4-40GB" if historical else "NVIDIA RTX 6000 Ada Generation")
        if not historical:
            assert env["board"]["arch"] == "sm_89" and env["board"]["sm_target"] == 675
        assert (key, index) in records, (frame, key, index, path)
        status, obs = trial(frame, index, records[key, index], r, q["phase"])
        result[f"log{r}"] = name
        result[f"status{r}"] = status
        data.append(obs)
    assert len(boards) == 1
    result["uuid"], = boards
    if not historical:
        assert result["uuid"].startswith("GPU-")
    if not all(data):
        result["status"] = "+".join(sorted({result[f"status{r}"] for r in ROUNDS} - {"ok"}))
        return result
    for r, stats in enumerate(data):
        result.update({k + str(r): stats[k] for k in FIELDS})
    result.update(valid=1, status="ok", **judge(frame, *data[1:]))
    return result


def score_group(group, raw, historical=False, partial=False):
    cells = [score_row(q, raw, historical, partial) for q in group]
    first = cells[0]
    frame = first["frame"]
    assert len({q.get("uuid") for q in cells if q.get("uuid")}) <= 1
    dev = [x for x in cells if x["dev"] == "1"]
    held = [x for x in cells if x["dev"] == "0"]
    assert dev and held and (frame == "E" or len(dev) == 1)
    complete = int(all(x["valid"] for x in cells))
    eligible = int(complete and (frame, first["identifier"]) != ("I", "18362"))
    meta = {k: first[k] for k in ("frame", "identifier", "url", "pr", "op", "selected")}
    accepted, repeated = 0, 0
    if all(t["valid"] for t in dev):
        gates = [screen([v["ratio" + str(r)] for v in dev]) for r in ROUNDS]
        meta.update({f"speed{r}": x[0] for r, x in enumerate(gates)})
        accepted = eligible * gates[0][1]
        repeated = eligible * int(all(z[1] for z in gates))
    flag = "ineligible" if not eligible else "below_gate" if not accepted else (
        "confirmed" if any(x["confirmed"] for x in held) else "no_confirmation")
    decision = dict(eligible=eligible, admitted=accepted, repeated=repeated, state=flag)
    for x in cells:
        x.update(**decision, in_denominator=int(accepted and x["selected"] == "1" and x["dev"] == "0"))
        x["counted"] = x.get("confirmed", "") if accepted and x["dev"] == "0" else ""
    meta.update(**decision, complete=complete, n_valid=sum(x["valid"] for x in cells), n_plan=len(cells),
                held=len(held), losses=sum(t.get("confirmed", 0) for t in held) if accepted else "",
                failed=" ".join(sorted({t["status"] for t in cells if t["status"] != "ok"})))
    meta.update({key: int(any(q[key] for q in held)) if accepted else "" for key in ASSIGN})
    return meta, cells


def rebuild(raw, *, historical=False, partial=False):
    plan = read(PREVIOUS / "workload_index.csv")
    groups = defaultdict(list)
    for q in plan:
        groups[q["frame"], q["identifier"]].append(q)
    assert len(groups) == 175 and len(plan) == 2367 and sum(q["dev"] == "0" for q in plan) == 2170
    assert set(ARMS) == {frame for frame, _ in groups}
    cards, cells = {}, {}
    for group in groups.values():
        card, rows = score_group(group, raw, historical, partial)
        if card["selected"] == "1":
            assert card["url"] not in cards
            cards[card["url"]] = card
        for x in rows:
            key = x["frame"], x["identifier"], x["index"]
            assert key not in cells
            cells[key] = x
    assert len(cells) == 2367 and len(cards) == 174
    assert {v["url"] for v in cells.values() if v["selected"] == "0"} == {"https://github.com/vllm-project/vllm/pull/20331"}
    if historical:
        check_index(cards, cells, PREVIOUS)
    return cards, cells


def check_index(cards, cells, tables):
    """Compare the independent block analysis to both original-style CPU ledgers."""
    plan = read(tables / "workload_index.csv")
    changes = read(tables / "change_index.csv")
    assert len(changes) == len(cards) == len({r["url"] for r in changes})
    assert len(plan) == len(cells) == len({(r["frame"], r["identifier"], r["index"]) for r in plan})
    for ref in changes:
        card = cards[ref["url"]]
        for key in ("identifier", "frame", "eligible", "admitted", "state"):
            assert str(card[key]) == ref[key]
        if card["eligible"]:
            assert isclose(float(ref["speed0"]), card["speed0"], rel_tol=1e-12)
            assert card["repeated"] == int(ref["repeated"])
        if card["admitted"]:
            for key in (*ASSIGN, "losses"):
                assert card[key] == int(ref[key])
    for ref in plan:
        q = cells[ref["frame"], ref["identifier"], ref["index"]]
        assert all(q[k] == ref[k] for k in IDENTITY)
        assert q["in_denominator"] == int(ref["in_denominator"])
        if q["eligible"]:
            for run in ROUNDS:
                for key in FIELDS[:7]:
                    field = key + str(run)
                    assert q[field] == float(ref[field]), (q["url"], field)
        if q["in_denominator"]:
            assert all(q[k] == int(ref[k]) for k in ASSIGN)


def device_tables(baseline, current, dest):
    for name, count in (("device_kernels.csv", 1483), ("device_review.csv", 884)):
        source = read(PREVIOUS / name)
        assert len(source) == len({r["fingerprint"] for r in source}) == count
        for row in source:
            key = row.get("arm", row.get("frame")), row.get("id", row["pr"]), row["index"]
            for board, data in (("a100_", baseline), (BOARD, current)):
                if data is None:
                    continue
                x = data[key]
                assert (row["url"], row["dev"], row["pr"]) == (x["url"], x["dev"], x["pr"])
                for col in row:
                    if not col.startswith(board):
                        continue
                    name_in_data = col[len(board):].replace("complete", "eligible")
                    value = str(x.get(name_in_data, ""))
                    if board == "a100_":
                        assert row[col] == value, (key, col, row[col], value)
                    else:
                        assert not row[col]
                        row[col] = value
        print("Matched every A100 field", name, count)
        if current is not None:
            write(dest / name, source)


def totals(label, rows):
    assert all(x["valid"] and x["dev"] == "0" and x["selected"] == "1" for x in rows)
    prs = {r["url"] for r in rows}
    out = dict(population=label, prs=len(prs), inputs=len(rows))
    for key in ASSIGN:
        out[key + "_prs"] = len({r["url"] for r in rows if r[key]})
        out[key + "_inputs"] = sum(r[key] for r in rows)
    out["gain_inputs"] = sum(t["raw_label"] == "gain" for t in rows)
    return out


def compare(old, new, dest):
    a_cards, a_cells = old
    b_cards, b_cells = new
    assert a_cards.keys() == b_cards.keys() and a_cells.keys() == b_cells.keys()
    paired = []
    by_pr = defaultdict(list)
    for key, a in a_cells.items():
        b = b_cells[key]
        assert all(a[name] == b[name] for name in IDENTITY)
        if a["selected"] == "0" or a["dev"] == "1":
            continue
        common = a["eligible"] and b["eligible"]
        frozen = common and a["admitted"]
        common_gate = frozen and b["admitted"]
        entry = dict(frame=a["frame"], pr=a["pr"], url=a["url"], identifier=a["identifier"],
                     index=a["index"], common=common, frozen=frozen, both_admitted=common_gate)
        for prefix, cell in (("a100_", a), (BOARD, b)):
            for col in ("eligible", "admitted", "status", "raw_label", "ratio0", "ratio1", "ratio2",
                        "lo1", "lo2", "hi1", "hi2", "delta1", "delta2", *ASSIGN):
                entry[prefix + col] = cell.get(col, "")
        paired.append(entry)
        by_pr[a["url"]].append((a, b))
    rows = []
    for url, a in a_cards.items():
        b = b_cards[url]
        assert a["identifier"] == b["identifier"] and a["frame"] == b["frame"]
        info = {k: a[k] for k in ("url", "pr", "op", "frame", "identifier", "held")}
        for prefix, card in (("a100_", a), (BOARD, b)):
            for col in ("eligible", "admitted", "state", "speed0", "repeated", "losses", "failed", *ASSIGN):
                info[prefix + col] = card.get(col, "")
        common = a["eligible"] and b["eligible"]
        info["frozen"] = common and a["admitted"]
        if info["frozen"]:
            held = by_pr[url]
            info.update(a100_losses_frozen=sum(x["confirmed"] for x, _ in held),
                        ada_losses_frozen=sum(y["confirmed"] for _, y in held),
                        same_input_losses=sum(x["confirmed"] and y["confirmed"] for x, y in held))
        rows.append(info)
    own = [[x for x in data.values() if x["in_denominator"]] for data in (a_cells, b_cells)]
    summary = [totals("a100_own", own[0]), totals("ada_own", own[1])]
    for group in ("common", "frozen", "both_admitted"):
        for prefix, cells in (("a100", a_cells), ("ada", b_cells)):
            subset = [cells[v["frame"], v["identifier"], v["index"]] for v in paired if v[group]]
            summary.append(totals(f"{prefix}_{group}", subset))
    transitions = []
    for label, source, field in (("all_prs", rows, "state"), ("frozen_inputs", [x for x in paired if x["frozen"]], "raw_label")):
        tally = Counter((x["a100_" + field], x[BOARD + field]) for x in source)
        for (a, b), count in sorted(tally.items()):
            transitions.append(dict(population=label, a100=a, rtx6000_ada=b, count=count))
    write(dest / "primary_summary.csv", summary)
    write(dest / "primary_changes.csv", rows)
    write(dest / "primary_inputs.csv", paired)
    write(dest / "primary_transitions.csv", transitions)
    write(dest / "ada_workloads.csv", b_cells.values())
    for r in summary:
        print(r["population"], f'{r["confirmed_prs"]}/{r["prs"]} PRs',
              f'{r["confirmed_inputs"]}/{r["inputs"]} held inputs')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=HERE / "results/merge")
    cli.add_argument("--out", type=Path, default=HERE / "results/tables")
    cli.add_argument("--baseline-only", action="store_true")
    args = cli.parse_args()
    if not __debug__ or args.out.resolve().is_relative_to(BASE.resolve()):
        cli.error("Enable assertions and keep the A100 archive read-only")
    previous = rebuild(BASE, historical=True)
    if args.baseline_only:
        device_tables(previous[1], None, None)
        return
    current = rebuild(args.raw)
    device_tables(previous[1], current[1], args.out)
    compare(previous, current, args.out)
    write(args.out / "primary_exclusions.csv", failures(current[1], args.raw))


if __name__ == "__main__":
    main()
