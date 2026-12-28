"""Fast, GPU-free tests of the replication's gates, audit and export invariants."""
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from . import (address, alignment, audit, bundle, held_pairs, isolation, journal, lineage, local_scores, models, nms, primary, products, recovery,
               regimes, replay, replica_report, reports, routes, runtime, screening, studies, topk_switch, verify)


class Decisions(TestCase):
    def test_address_forecasts_and_unknown_targets(self):
        self.assertEqual(reports.members("address_transfer"), ["address_transfer --new-recording"])
        self.assertEqual(reports.original.STAGES["address_transfer"], ["address_transfer"])
        for flag in ("0", "1"):
            for state in ("unresolved", "unstable", "ineligible"):
                self.assertEqual(address.decision(flag, state), state)
        self.assertEqual(address.decision("1", "inside"), "unsupported")
        self.assertEqual(address.decision("0", "slower"), "miss")
        self.assertEqual(address.decision("1", "slower"), "hit")
        self.assertEqual(address.decision("0", "faster"), "clear")
        with self.assertRaises(AssertionError):
            address.decision("0", "")

    @staticmethod
    def block(new=12, old=10):
        return dict(order=[["old", "new"]] * 31, samples=dict(old=[old] * 31, new=[new] * 31))

    def test_strict_loss_and_absolute_cutoffs(self):
        edge = primary.numbers(self.block())
        larger = primary.numbers(self.block(13))
        for a, b in ((edge, larger), (larger, edge)):
            self.assertEqual(primary.judge("A", a, b)["raw_label"], "other")
        self.assertEqual(primary.judge("M", larger, larger)["joint2"], 1)
        just_two = primary.numbers(self.block(8, 6))
        decision = primary.judge("K", larger, just_two)
        self.assertEqual((decision["confirmed"], decision["plus2"]), (1, 0))

    def test_boundary_depends_on_historical_series(self):
        equal = primary.numbers(self.block(1 / 1.1, 1))
        self.assertEqual(primary.judge("F", equal, equal)["raw_label"], "gain")
        self.assertEqual(primary.judge("I", equal, equal)["raw_label"], "other")

    def test_disputed_losses_retain_block_identity_and_strict_decimal_count(self):
        for n in (20, 21):
            raw = dict(old=[25.599999] * n + [10] * (31 - n), new=[30.719999] * n + [12] * (31 - n))
            q = replica_report.lower_pair(raw)
            self.assertEqual(q["decimal_above"], n)
            self.assertEqual(q["above"], n)
            self.assertEqual(q["block"], 0 if n == 21 else 30)
            self.assertEqual(q["lo"] > 1.2, n == 21)
            self.assertEqual(q["lo"], q["new_us"] / q["old_us"])
        with self.assertRaises(ValueError):
            replica_report.lower_pair(dict(old=[1] * 30, new=[2] * 31))

    def test_grouped_readers_require_same_decisions_and_absolute_cutoffs(self):
        shared = dict(valid="1", ratio1="1.25", ratio2="1.31", harmed="1", gain="0")
        q = dict(shared, lower="1.21", upper="1.41", delta_lower="2", harm2="0")
        t = dict(shared, lo="1.21", hi="1.41", delta_lo="2", plus2="0")
        self.assertEqual(regimes.decision(q, True), regimes.decision(t, False))
        self.assertEqual(regimes.decision(q, True)["label"], "loss")
        with self.assertRaises(AssertionError):
            regimes.decision(dict(t, plus2="1"), False)
        with self.assertRaises(AssertionError):
            regimes.decision(dict(q, lower="1.20"), True)
        absent = dict(valid="0", harmed="", gain="")
        self.assertEqual(regimes.decision(absent, False), dict(label="missing"))

    def test_warning_uses_first_round_only(self):
        probe = dict(frame="K", pr="1", ratio0=1.2)
        loss = dict(confirmed=1, lo1=1.21, lo2=1.22, ratio0=1.5)
        unclear = dict(confirmed=0, hi1=1.2, hi2=1.21)
        ruled = dict(unclear, hi2=1.2)
        rows, totals = screening.assess({}, {"a": [(probe, loss)],
                                             "b": [(dict(probe, ratio0=1.21), unclear),
                                                   (dict(probe, ratio0=1.22), ruled)]})
        self.assertEqual([q["item_1.20"] for q in rows], [0, 1])
        pr, inputs = [q for q in totals if q["panel"] == "all" and q["rule"] == "item_1.20"]
        self.assertEqual((pr["n"], pr["missed"], pr["blocked_other"], pr["blocked_unresolved"]), (2, 1, 1, 1))
        self.assertEqual((inputs["n"], inputs["alerts"], inputs["blocked_unresolved"]), (3, 2, 1))

    def test_dispatch_paths_distinguish_board_and_preflight(self):
        prefix = "source/experiments/merge/"
        for name, expected in [(prefix+"results/lm/a", "merge/lm/a"),
                               (prefix+"attempts/b", "attempts/b"),
                               ("replicas/gpu3/lm/c", "replicas/gpu3/lm/c")]:
            self.assertEqual(journal.target(name), expected)
        with self.assertRaises(AssertionError):
            journal.target("replicas/gpu3/../gpu0/x")

    def test_other_boards_must_match_ada_only_trial(self):
        def trial(folder, gpu, *, digest="same", order=("new", "old")):
            path = folder / "history/ada_only-1.jsonl.gz"
            path.parent.mkdir(parents=True)
            board = dict(gpu=gpu, index=gpu, uuid=f"GPU-{gpu}", sm_target=675, arch="sm_89")
            events = [dict(kind="env", s=0, board=board, seed=123),
                      dict(kind="case", s=1, index=0, hashes=digest),
                      dict(kind="time", s=2, index=0, phase="trial", samples={"new":[2], "old":[1]}, order=order),
                      dict(kind="done", s=3)]
            with gzip.open(path, "wt") as stream:
                for event in events:
                    print(json.dumps(event), file=stream)
            return folder

        with TemporaryDirectory() as tmp:
            initial = trial(Path(tmp) / "initial", 3)
            fresh = trial(Path(tmp) / "fresh", 0)
            result, = replica_report.schedules(fresh, 0, initial)
            self.assertEqual((result["has_reference"], result["initial_gpu"], result["vs_initial_same_order"]),
                             (0, 3, 1))
            for bad in (trial(Path(tmp) / "changed", 0, digest="other"),
                        trial(Path(tmp) / "swapped", 0, order=("old", "new"))):
                with self.assertRaises(AssertionError):
                    list(replica_report.schedules(bad, 0, initial))

    def test_chain_skip_needs_matching_resource_receipt_and_next_order(self):
        start = dict(seed=21, board=dict(optin_shared_bytes=101376))
        first = dict(kind="case", run=1, position=0, draw=55, payload=dict(meta={"input": "sample"}))
        next_case = dict(first, position=1, draw=56)
        limit = dict(required=131072, limit=101376, resource="shared memory")
        unavailable = dict(kind="unavailable", arm="old", **limit)
        end = dict(kind="finish", valid=False)
        timer = dict(kind="time", order=[["old", "aa", "new"]] * 31)
        a, b = ("3465", "8"), ("3465", "13")
        before = {a: [first, timer, dict(end, valid=True)], b: [next_case, timer, dict(end, valid=True)]}
        primary = {a: [dict(draw=55, meta=first["payload"]["meta"]), dict(kind="unavailable", arms=dict(old=limit)), end]}

        def results(event, order):
            after = {a: [first, event, end], b: [next_case, order, dict(end, valid=True)]}
            with patch.object(alignment, "contents", side_effect=[(start, v) for v in (before, after, primary)]):
                return list(alignment.grouped_trial(Path("raw"), Path("chain/lm-1.jsonl.gz")))
        skipped, good = results(unavailable, timer)
        self.assertEqual((skipped["unavailable"], skipped["matched_blocks"], good["matched_blocks"]), (1, 0, 31))
        with self.assertRaises(AssertionError):
            results(dict(unavailable, required=163840), timer)
        with self.assertRaises(AssertionError):
            results(unavailable, dict(timer, order=[["new", "aa", "old"]] * 31))

    def test_ranks_and_pairing(self):
        event = self.block()
        event["samples"]["new"] = list(range(31, 0, -1))
        result = primary.numbers(event)
        self.assertEqual([result[k] for k in ("joint_lo", "lo", "ratio", "hi")], [.4, 1.1, 1.6, 2.1])
        event["samples"]["old"] = list(range(1, 32))
        self.assertEqual(primary.numbers(event)["joint_lo"], 4 / 28)
        self.assertEqual(primary.numbers(event)["joint_hi"], 28 / 4)
        self.assertEqual(primary.numbers(event)["delta_lo"], -10)

    def test_incomplete_or_corrupt_blocks_stop(self):
        for issue in ("repeat", "short", "zero", "nan"):
            event = self.block()
            if issue == "repeat":
                event["order"][2] = ["old", "old"]
            elif issue == "short":
                event["samples"]["new"].pop()
            else:
                event["samples"]["old"][7] = 0 if issue == "zero" else float("nan")
            with self.subTest(issue=issue), self.assertRaises(AssertionError):
                primary.numbers(event)

    def test_development_uses_per_input_worst_case_and_geometric_mean(self):
        self.assertEqual(primary.screen([1 / 1.10])[1], 1)
        self.assertEqual(primary.screen([0.20, 1.20])[1], 1)
        self.assertEqual(primary.screen([0.20, 1.21])[1], 0)
        self.assertEqual(primary.screen([0.9, 1.0])[1], 0)

    def test_probe_and_capacity_have_no_timing_label(self):
        self.assertEqual(primary.probe_status([dict(kind="failed")]), "probe_error")
        self.assertEqual(primary.probe_status([dict(kind="probe", valid=False)]), "probe_numeric")
        self.assertEqual(primary.probe_status([dict(kind="probe", valid=True, checks=[dict(passed=True)])]), "ok")
        e = dict(kind="unavailable", index=6, run=0, valid=False, arms={
            "new": dict(resource="shared memory", required=114688, limit=101376)})
        self.assertEqual(list(primary.shortfalls(e)), [("new", 114688, 101376)])
        self.assertEqual(primary.trial("A", "6", [e], 0, "original"), ("resource", None))
        with self.assertRaises(AssertionError):
            primary.trial("A", "6", [e, dict(kind="time", index=6, run=0)], 0, "original")

    def test_gates_are_decided_before_counting_losses(self):
        dev = dict(frame="I", identifier="12", pr="12", url="url", op="op", selected="1",
                   uuid="GPU-1", dev="1", valid=1, ratio0=0.8, ratio1=1.0, ratio2=0.7, status="ok")
        held = dict(dev, dev="0", confirmed=1, plus2=1, joint=1, joint2=1)

        def evaluate(d, h):
            with patch.object(primary, "score_row", side_effect=lambda q, *_: q.copy()):
                return primary.score_group([d, h], Path("unused"))
        card, (_, cell) = evaluate(dev, held)
        self.assertEqual((card["admitted"], card["repeated"], cell["counted"]), (1, 0, 1))
        for a, b in ((dict(dev, ratio0=1.0), held), (dict(dev, identifier="18362"), held),
                     (dev, dict(held, valid=0, status="resource"))):
            card, (_, cell) = evaluate(a, b)
            self.assertEqual((card["admitted"], card["confirmed"], cell["in_denominator"]), (0, "", 0))
        with self.assertRaises(AssertionError):
            evaluate(dev, dict(held, uuid="GPU-2"))

    def test_sm_count_changes_only_the_affected_dispatch(self):
        for n, rows, old, a100, ada in (
            (512, 143, "bitonic", "bitonic", "bitonic"),
            (513, 109, "bitonic", "radix", "bitonic"),
            (1024, 142, "bitonic", "radix", "bitonic"),
            (1024, 143, "bitonic", "radix", "radix"),
            (1025, 1, "cub", "cub", "cub"),
        ):
            self.assertEqual(routes.route("new", n, rows, 108), a100)
            self.assertEqual(routes.route("new", n, rows, 142), ada)
            self.assertEqual(routes.route("old", n, rows, 142), old)
        self.assertEqual(routes.identify(["init_indices", "cub::sort"]), "cub")
        with self.assertRaises(ValueError):
            routes.identify(["unknown"])

    def test_stock_trigger_and_graph_reuse_are_separate(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            routes.submissions(primary.PREVIOUS, out)
            stock = primary.read(out / "stock_topk.csv")
            replay = primary.read(out / "submit_topk.csv")
            self.assertEqual(len(stock), 42)
            self.assertEqual(sum(int(q["a100_hit"]) for q in stock), 5)
            self.assertEqual(sum(int(q["a100_harmed"]) for q in stock), 3)
            self.assertEqual(len(replay), 16)
            self.assertEqual(sum(int(q["chosen"]) for q in replay), 10)
            rejected, = (q for q in replay if q["a100_valid"] == "0")
            self.assertEqual((rejected["a100_ratio"], rejected["a100_steady_harm"]), ("", ""))


class Monitoring(TestCase):
    def setUp(self):
        self.ok = dict(sm=675, gr=675, mem=9501, other=0, temp=61, flags=0, util=99)

    def test_gpu_telemetry(self):
        runtime.validate(self.ok, active=True)
        runtime.validate(dict(self.ok, mem=405))
        for key, bad in (("sm", 660), ("gr", 690), ("mem", 405), ("other", 1), ("temp", 90), ("flags", 8)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                runtime.validate(dict(self.ok, **{key: bad}), active=True)

    def trace(self, *, status=0, gpu=1, reverse=False, **changes):
        tag = "monitors/GPU-x/trace.csv.gz"
        sidecar = dict(index=1, uuid="GPU-x", status=status, monitor=tag, start=150, end=250)
        f = io.StringIO()
        item = dict(self.ok, uuid="GPU-x", index=1, watts=45, pids="44", ns=100, session="44")
        writer = csv.DictWriter(f, fieldnames=list(item))
        writer.writeheader()
        writer.writerow(dict(item, pids="", session=""))
        writer.writerow(dict(item, ns=95 if reverse else 200, **changes))
        linked = [dict(uuid="GPU-x", gpu=gpu, seconds=1e-8, pid=44, native_children=0)]
        with ZipFile(io.BytesIO(), "w") as z:
            z.writestr(audit.meta(tag), json.dumps(sidecar))
            z.writestr(tag, gzip.compress(f.getvalue().encode()))
            result = audit.monitor(z, tag, linked)
        return result, linked[0]["pid_observed"]

    def test_identify_monitor_and_spot_interference(self):
        result, observed = self.trace()
        self.assertEqual((result["busy_samples"], observed), (1, 1))
        for change in (dict(status=1), dict(gpu=2), dict(reverse=True), dict(uuid="GPU-z"),
                       dict(pids="44 66"), dict(session="0")):
            with self.assertRaises(AssertionError):
                self.trace(**change)
        with self.assertRaises(RuntimeError):
            self.trace(other=1)
        with self.assertRaises(RuntimeError):
            self.trace(sm=660)

    def test_guard_recovery_does_not_relax_acceptance(self):
        reading = dict(self.ok, pids="42", session="41")
        self.assertEqual(recovery.reason(reading), "")
        self.assertEqual(recovery.reason(dict(reading, mem=9500)), "memory_clock")
        self.assertEqual(recovery.reason(dict(reading, session="", other=1)), "busy_before_launch")
        self.assertEqual(recovery.reason(dict(reading, pids="42 57", other=1)), "foreign_compute")
        self.assertEqual(recovery.reason(dict(reading, flags=4)), "power_cap")
        self.assertEqual(recovery.reason(dict(reading, session="", pids="", flags=4)), "power_cap_before_launch")
        for update in (dict(sm=660, mem=9500), dict(mem=405), dict(flags=8), dict(other=2),
                       dict(flags=4, other=1), dict(flags=4, mem=9500), dict(flags=12), dict(flags=4, temp=90)):
            with self.assertRaises(RuntimeError):
                recovery.reason(dict(reading, **update))
        with self.assertRaises(RuntimeError):
            runtime.validate(dict(reading, flags=4), active=True)
        with self.assertRaises(RuntimeError):
            runtime.validate(dict(reading, mem=9500), active=True)

    def test_in_process_readings_between_guard_samples(self):
        low = dict(self.ok, mem=9500, util=94)
        high = dict(low, util=95)
        block = dict(kind="time", s=1, hw=self.ok, hw_begin=low,
                     snapshots={"old": high, "new": self.ok})
        self.assertEqual(dict(audit.readings(block)), {
            "hw": self.ok, "hw_begin": low, "snapshots/old": high, "snapshots/new": self.ok})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "observations.jsonl.gz"
            def events(*rows):
                with gzip.open(path, "wt") as f:
                    for row in rows:
                        print(json.dumps(row), file=f)
                return list(recovery.clock_events(path))

            self.assertEqual(events(dict(block, snapshots={})), [])
            hits = events(block, dict(kind="done", s=2, hw=high))
            self.assertEqual([(h["field"], h["line"]) for h in hits], [("snapshots/old", 1), ("hw", 2)])
            with self.assertRaises(RuntimeError):
                events(dict(block, hw_begin=dict(low, other=1)))

    def test_entire_clock_job_and_mirrors_are_excluded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "released"
            old, new = [f"monitors/GPU-x/{i}.csv.gz" for i in (1, 2)]
            # Two raw files share a guard. Only the second contains a bad reading.
            paths = [root / f"replicas/gpu1/t/{i}.jsonl.gz" for i in range(2)]
            job = SimpleNamespace(paths=paths, output=paths[0], key="T/t", stage="0")
            info = dict(uuid="GPU-x", index=1, monitor=old, status=0, command=["test"], start=10, end=20)
            log = root / "console"
            log.write_text(f"GPU 1 GPU-x monitor={old}\n")
            (root / old).parent.mkdir(parents=True)
            (root / audit.meta(old)).write_text(json.dumps(info))
            row = dict(self.ok, other=0, uuid="GPU-x", index=1, pids="45", session="45", ns=15)
            with gzip.open(root / old, "wt") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerow(dict(row, pids="", session="", ns=9))
                w.writerow(row)

            def raw(p, tag, memory, order=("old", "new")):
                p.parent.mkdir(exist_ok=True, parents=True)
                board = dict(index=1, uuid="GPU-x", monitor=tag)
                with gzip.open(p, "wt") as stream:
                    print(json.dumps(dict(kind="env", board=board, seed=1, digest={"a": "b"})), file=stream)
                    print(json.dumps(dict(kind="time", order=order, s=.5)), file=stream)
                    print(json.dumps(dict(kind="done", s=1, hw=dict(self.ok, mem=memory))), file=stream)

            for i, file in enumerate(paths):
                raw(file, old, 9501-i)
                link = root / "by-device/GPU-x" / file.relative_to(root)
                link.parent.mkdir(exist_ok=True, parents=True)
                link.hardlink_to(file)
            with redirect_stdout(io.StringIO()):
                self.assertTrue(recovery.quarantine_clock(root, job, 1, log))
            self.assertFalse(any(p.exists() for p in paths))
            self.assertEqual(list((root / "by-device").rglob("*.jsonl.gz")), [])
            recovery.preserve(root, out)
            self.assertEqual(audit.logs(out), [])
            for p in paths:
                raw(out / p.relative_to(root), new, 9501)
            for command in (["test"], ["changed"]):
                with ZipFile(out / "monitors.zip", "w") as z:
                    z.writestr(audit.meta(new), json.dumps(dict(info, monitor=new, start=21, end=30, command=command)))
                if command == ["test"]:
                    recovery.verify(out, out)
                    rows = primary.read(out / "interrupted.csv")
                    self.assertEqual([(r["replacement"], r["mem"]) for r in rows], [(new, "9500")] * 2)
                    self.assertEqual([r["replayed_orders"] for r in rows], ["1", "1"])
                    path = out / paths[0].relative_to(root)
                    raw(path, new, 9501, order=("new", "old"))
                    with self.assertRaises(AssertionError):
                        recovery.verify(out, out)
                    raw(path, new, 9501)
                else:
                    with self.assertRaises(AssertionError):
                        recovery.verify(out, out)

    def test_pending_work_needs_two_idle_samples_after_contention(self):
        with patch.object(recovery.time, "sleep") as pause, redirect_stdout(io.StringIO()):
            recovery.wait_until_idle(lambda: [], 0)
            pause.assert_not_called()
            samples = iter([[1], [], [1], [], []])
            recovery.wait_until_idle(lambda: next(samples), 0)
            self.assertEqual(pause.call_count, 4)

    def test_additional_observer_requires_clear_log_and_clean_exit(self):
        start = "1000000000 1970-01-01T00:00:01Z Guard boundary watch started"
        first = "1100000000 1970-01-01T00:00:01Z scans=1 outsiders=0"
        second = "301100000000 1970-01-01T00:05:01Z scans=996 outsiders=0"
        last = "302000000000 1970-01-01T00:05:02Z Complete scans=999"
        good = [start, first, second, last]
        summary = isolation.clean_observation(good)
        self.assertEqual((summary["heartbeats"], summary["scans"]), (2, 999))
        traces = [dict(start_ns=str(a), end_ns=str(b)) for a, b in (
            (0, summary["start_ns"]), (10, 2_000_000_000), (summary["start_ns"], summary["end_ns"]))]
        self.assertEqual(isolation.coverage(summary, traces),
                         dict(sessions_before=1, sessions_partial=1, sessions_full=1, last_end_ns=302000000000))
        with self.assertRaises(AssertionError):
            isolation.coverage(dict(summary, end_ns=summary["end_ns"] - 1), traces)
        with self.assertRaises(AssertionError):
            isolation.coverage(summary, traces[:1])
        for bad in (good[:-1], [start, second, first, last],
                    [start, first, second.replace("996", "1"), last],
                    [start, first, second.replace("outsiders=0", "outsiders=1"), last],
                    [start, first, "3000000000 1970-01-01T00:00:03Z OUTSIDE [(0, 101)]",
                     "4000000000 1970-01-01T00:00:04Z CLEAR", second, last]):
            with self.subTest(events=bad), self.assertRaises(AssertionError):
                isolation.clean_observation(bad)

    def test_isolated_replica_preserves_gpu_path_and_excludes_mirror(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "copy"
            names = ("merge/warper/test-1.jsonl.gz", "replicas/gpu2/lm/test-1.jsonl.gz")
            for i, name in enumerate(names):
                key = f"15700-{i}"
                folder = root / "attempts/host-overlap" / key
                path, mirror = isolation.locations(folder, Path(name))
                self.assertFalse(mirror.is_relative_to(path.parent))
                tag = "monitors/GPU-test/" + key + ".csv.gz"
                for p in (path, mirror, root / tag):
                    p.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(path, "wt") as f:
                    print(json.dumps({"board": {"monitor": tag}}), file=f)
                mirror.hardlink_to(path)
                (root / tag).write_bytes(b"synthetic trace")
                (root / audit.meta(tag)).write_text("{}")
                self.assertEqual(isolation.outputs(folder), [path])
                isolation.preserve(root, out, partial=True)
                saved = out / "history/host-overlap" / key
                self.assertEqual(isolation.outputs(saved), [saved / name])
                self.assertFalse((saved / "links").exists())
                self.assertEqual((saved / name).read_bytes(), path.read_bytes())
            with self.assertRaises(AssertionError):
                isolation.locations(root, Path("replicas/../../bad"))


class Portability(TestCase):
    def test_write_read_and_tamper(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sub/report.csv"
            primary.write(path, [dict(index=0, key="a"), dict(index=1, key="b", extra=2)])
            self.assertEqual(primary.read(path)[0]["extra"], "")
            primary.write(root / "sha256.csv", verify.inventory(root))
            with redirect_stdout(io.StringIO()):
                verify.checksums(root)
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(AssertionError):
                verify.checksums(root)

    def test_reader_helpers_do_not_write_legacy_results(self):
        with TemporaryDirectory() as tmp, patch.object(reports, "BASE", Path(tmp) / "results"):
            Path(tmp, "locked.sh").write_text("original launcher")
            with self.assertRaises(RuntimeError):
                reports.run_scaled(tmp)
            with self.assertRaises(RuntimeError):
                reports.run_fixed()

    def test_portable_bundle_hashes_members_and_survives_interrupted_rebuild(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            a, b = root / "a.zip", root / "b.zip"
            source = root / "file.csv"
            source.write_bytes(b"header\nvalue\n")
            with patch.object(bundle, "members", return_value=[("data/file.csv", source)]):
                bundle.bundle(a)
                bundle.bundle(b)
                self.assertEqual(a.read_bytes(), b.read_bytes())
                with ZipFile(a) as z:
                    self.assertEqual(z.read("data/file.csv"), source.read_bytes())
                    self.assertIn(verify.digest(source) + "  data/file.csv\n", z.read("FILES.sha256").decode())
                source.unlink()
                with self.assertRaises(FileNotFoundError):
                    bundle.bundle(a)
                self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_report_packaging(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp) / "staged"
            out = Path(tmp) / "archive"
            for table in ("replication/evidence", "replication/aux", "device_review"):
                primary.write(folder / (table + ".csv"), [dict(label=table)])
            reports.package(folder, out)
            reports.validate(out, rebuilt=folder, unpack=out.parent / "view")
            self.assertTrue((out / "replication/evidence.csv").is_file())
            self.assertTrue((out.parent / "view/replication/aux.csv").is_file())
            self.assertFalse((out.parent / "view/device_review.csv").exists())
            (out / "replication/evidence.csv").write_text("tampered")
            with self.assertRaises(AssertionError):
                reports.validate(out)

    def test_cubin_fingerprint_retains_order_and_architecture(self):
        a = dict(cubin=0, index=0, arch=89, symbol="a", text="1", size=16)
        b = dict(a, index=1, symbol="b", text="2")
        digest = products.fingerprint([a, b])
        self.assertEqual(digest, products.fingerprint([{k: str(v) for k, v in a.items()}, b]))
        self.assertNotEqual(digest, products.fingerprint([b, a]))
        self.assertNotEqual(digest, products.fingerprint([a, dict(b, text="3")]))
        renamed = [a, dict(b, symbol="c")]
        self.assertNotEqual(digest, products.fingerprint(renamed))
        self.assertEqual(products.fingerprint([a, b], symbols=False), products.fingerprint(renamed, symbols=False))
        with self.assertRaises(AssertionError):
            products.fingerprint([dict(a, arch=80)])

    def test_scaled_receipts_stay_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipts = {}
            for folder, prefix in (("merge", "cache_"), (products.SCALED, "clean_")):
                rows, sections = [], []
                for rev in ("old", "new"):
                    for k in (8, 16):
                        path = f"cccl/unit/million_{rev}_{k}"
                        key = dict(path=path, arm="measured", id="scaled", revision=rev, k=k)
                        code = dict(key, cubin=1, index=0, arch=89, symbol=folder, text=path, size=16)
                        size = dict(binary=folder, host=rev, size=64, host_size=16, sections=1)
                        rows.append(dict(key, **size, count=2**20, commit=rev, input="i", extracted="e", helper="h"))
                        sections.append(code)
                        digest = dict(size, named=products.fingerprint([code]),
                                      device=products.fingerprint([code], symbols=False))
                        receipts.setdefault(path, dict(path=path)).update({prefix+n: v for n, v in digest.items()})
                primary.write(root / folder / "scaled_builds.csv", rows)
                primary.write(root / folder / "scaled_code.csv", sections)
            primary.write(root / products.RECEIPT, receipts.values())
            for records in products.scaled_inputs(root):
                self.assertEqual([r["arm"] for r in records], ["measured"] * 4 + ["rebuild"] * 4)
            rebuild = root / products.SCALED / "scaled_builds.csv"
            self.assertTrue(all(v["arm"] == "measured" for v in primary.read(rebuild)))
            for field in ("binary", "commit", "input", "helper", "k"):
                with self.subTest(field=field), self.assertRaises(AssertionError):
                    primary.write(rebuild, [dict(rows[0], **{field: "altered"}), *rows[1:]])
                    products.scaled_inputs(root)
            primary.write(rebuild, rows)
            primary.write(root / products.SCALED / "scaled_code.csv", [dict(sections[0], text="changed"), *sections[1:]])
            with self.assertRaises(AssertionError):
                products.scaled_inputs(root)

    def test_every_historical_table_has_a_disposition(self):
        with TemporaryDirectory() as tmp, patch.object(reports, "BASE", Path(tmp) / "reference"):
            root = Path(tmp) / "new"
            out = root / "tables"
            with patch("experiments.merge.check_device_keys.SNAPSHOT", ("kernels",)):
                for family, suffixes in (("control", "preflight probe files mixtures"),
                                         ("residency", "cases checks edges paired runs totals")):
                    for name in suffixes.split():
                        primary.write(reports.BASE / f"tables/{family}_{name}.csv", [dict(value=1)])
                for name in ("device_kernels", "scaled_rebuild", "replication/evidence"):
                    primary.write(reports.BASE / f"tables/{name}.csv", [dict(value=1)])
                primary.write(out / "device_kernels.csv", [dict(value=1)])
                primary.write(root / "reports/index.csv", [dict(name="replication/evidence.csv", archive="part.zip")])
                reports.coverage(root, out, out)
                rows = {q["name"]: q for q in primary.read(out / "report_coverage.csv")}
                self.assertEqual(rows["scaled_rebuild.csv"]["status"], "no_second_build")
                self.assertEqual(rows["replication/evidence.csv"]["ada"], "reports/part.zip")
                self.assertEqual(rows["device_kernels.csv"]["ada"], "tables/device_kernels.csv")
                (root / products.SCALED).mkdir()
                with self.assertRaises(AssertionError):
                    reports.coverage(root, out, out)

    def test_controls_and_smoke_precede_replays(self):
        plans = {k: [] for k in verify.PARTS}
        plans["fixtures"] = [dict(series="K", gpu="2")]
        plans["secondary"] = [dict(series=k, gpu="2") for k in ("backend", "warper", "warper")]
        jobs = list(replay.batches(plans, 2, ("controls",)))
        self.assertEqual([q[0] for q in jobs],
                         ["fixture-smoke", "occupancy", "fixture-time", "paired", "suites", "secondary"])
        self.assertEqual(jobs[3][-1], "backend")
        self.assertEqual(jobs[-1][3:], ("warper",))

    def test_paddle_native_and_untimed_donor(self):
        for sms, expected in ((108, [64, 256, 512, 512]), (142, [64, 128, 512, 512])):
            self.assertEqual([topk_switch.threads(n, sms) for n in topk_switch.WIDTHS], expected)
        self.assertEqual(topk_switch.chosen(65536, 4, 142), "b256c1")
        self.assertEqual(topk_switch.chosen(65536, 64, 142), "b256c5")
        self.assertNotIn(65536, topk_switch.WIDTHS)
        self.assertEqual(topk_switch.projected(["fall_b128c1", "fall_new", "rise_b128c5", "rise_b256c5"]),
                         ["fall_new", "rise_b256c5"])
        plans = {k: [] for k in verify.PARTS}
        plans["secondary"] = [dict(series="topk_switch", gpu="0")]
        jobs = list(replay.batches(plans, 0, ("controls",)))
        self.assertEqual([q[0] for q in jobs], ["occupancy", "suites", "paddle-smoke", "secondary"])

    def test_posthoc_router_reader_waits_for_writers(self):
        plans = {k: [] for k in verify.PARTS}
        plans["secondary"] = [dict(series="ci", name="ids", gpu="2"),
                              dict(series="ci", name="router", gpu="3")]
        initial = list(replay.batches(plans, 2, ("controls",)))
        self.assertIn("--defer-router-audit", next(r for r in initial if r[0] == "paired"))
        self.assertEqual(list(replay.after_boards(plans, [2, 3], ["controls"])),
                         [(2, ("router-audit", "secondary", "--only", "ci/ids"))])
        self.assertFalse(list(replay.after_boards(plans, [3], ["controls"])))
        self.assertFalse(list(replay.after_boards(plans, [2, 3], ["models"])))

    def test_classifier_plans_wait_for_all_local_jobs(self):
        plans = {k: [] for k in verify.PARTS}
        plans["secondary"] = [dict(series=s, name="g06p", gpu=g) for s, g in
                              (("bias_local", "1"), ("bias_full", "0"), ("bias_full", "2"))]
        pre = list(replay.batches(plans, 0, ("controls",)))
        self.assertFalse(any("bias_full" in row for row in pre))
        self.assertIn("bias_local", list(replay.batches(plans, 1, ("controls",)))[-1])
        self.assertEqual(list(replay.after_boards(plans, [0, 1, 2], ["controls"])),
                         [(i, ("bias-models", "secondary", "--series", "bias_full")) for i in (0, 2)])

    def test_offset_plan_waits_for_detections_across_cards(self):
        plans = {k: [] for k in verify.PARTS}
        plans["secondary"] = [dict(series="nms_offset", name="lite", gpu="1"),
                              dict(series="nms_models", name="lite", gpu="3")]
        self.assertFalse(any("nms_offset" in t for t in replay.batches(plans, 1, ("controls",))))
        self.assertEqual(list(replay.after_boards(plans, [1, 3], ("controls",))),
                         [(1, ("nms-offset", "secondary", "--series", "nms_offset"))])
        self.assertEqual(nms.sources("lite"), [Path(f"nms_models/lite-{r}.jsonl.gz") for r in range(3)])
        self.assertEqual(nms.sources("cap"), [Path(f"nms_cap/faster-{r}.jsonl.gz") for r in range(3)])
        with self.assertRaises(ValueError):
            nms.sources("missing")

    def test_detector_gate_keeps_invalid_unstable_and_inactive_separate(self):
        rows = [dict(slot=str(i), run=str(i // 12), valid="1", active="1", aa="1",
                     ratio="1.02", ratio_dup="1.02") for i in range(36)]
        effect = dict(valid="36", active="24", ratio="1.02", lo="1.02", hi="1.02",
                      decision="loss", decision2="bounded")
        nms.model_check(rows, effect)
        rows[0]["valid"] = "0"
        with self.assertRaises(AssertionError):
            nms.model_check(rows, dict(effect, valid="35"))
        nms.model_check(rows, dict(effect, valid="35", decision="invalid", decision2="invalid"))
        rows[0]["valid"] = "1"
        for t in rows[12:]:
            t.update(active="0", aa="1.01")
        nms.model_check(rows, dict(effect, active="0", decision="unstable", decision2="unstable"))
        for t in rows[12:]:
            t["aa"] = "1.0"
        nms.model_check(rows, dict(effect, active="0", decision="inactive", decision2="inactive"))

    def test_offset_choice_bounds_and_image_order(self):
        def request(i, n):
            return [dict(kind="input", image=i, config="default", tensor=str(i)),
                    dict(kind="site", info={"n": n}, phase="rpn"), dict(kind="end_input")]
        source = sum((request(i, n) for i, n in enumerate((5000, 25000, 5001, 25001))), [])
        self.assertEqual(list(nms.observations(source, offset=False)),
                         [(i, "default", str(i), ["rpn"]) for i in (1, 2)])
        with self.assertRaises(AssertionError):
            list(nms.observations(source[:-1], offset=False))

    def test_resume_missing_job_only_on_assigned_board(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mark = root / "attempts/interrupted/event/incident.json"
            mark.parent.mkdir(parents=True)
            dest = "sites/gn-unet-1.jsonl.gz"
            raw = "source/experiments/merge/results/" + dest
            mark.write_text(json.dumps(dict(gpu=3, files=[raw], panel="sites/gn-unet", stage="1")))
            plans = dict(panels=[dict(gpu="3", target=dest, series="sites", name="gn-unet", stage="1")],
                         supplements=[])
            self.assertFalse(list(replay.interrupted_models(root, plans, 1)))
            self.assertEqual(list(replay.interrupted_models(root, plans, 3)), [
                ("retry-panels", "panels", "--only", "sites/gn-unet", "--stage", "1")])
            (root / raw).parent.mkdir(parents=True)
            (root / raw).touch()
            self.assertFalse(list(replay.interrupted_models(root, plans, 3)))
class Followups(TestCase):
    def test_forecast_uses_local_costs_while_matching_the_original_site(self):
        r = dict(model="resnet", size=224, batch=1, site=0, name="bn1", signature=0, width=25088,
                 node="sample", valid=1, first=1, delta0=9., ratio0=2., best=0, worst=1, accepted=0)
        key = ("resnet", 224, 1)
        fixed = {key: [r]}
        new = dict(r, delta0=-3., ratio0=.6, best=1, worst=0, accepted=1)
        observed, rows = local_scores.match(fixed, [new])
        self.assertEqual((fixed[key][0]["delta0"], observed[key][0]["delta0"]), (9., -3.))
        self.assertEqual((rows[0]["a100_best"], rows[0]["ada_best"]), (0, 1))
        for change in (dict(node="other"), dict(first=0), dict(width=1024)):
            with self.assertRaises(AssertionError):
                local_scores.match(fixed, [dict(new, **change)])

    def test_host_overlap_requires_idle_on_all_involved_boards(self):
        observations = [(100, 101, 0, "foreign_compute"), (102, 103, 3, "foreign_compute"),
                        (115, 115, 3, "busy_before_launch"), (320, 321, 2, "foreign_compute")]
        spans = isolation.windows(observations, {0: [90, 120], 3: [150], 2: [201, 330]})
        self.assertEqual([s["devices"] for s in spans], ["0 3", "2"])
        self.assertEqual(spans[0]["busy_before_launch"], 1)
        self.assertEqual(spans[0]["foreign_compute"], 2)
        self.assertEqual(isolation.overlap(80, 100, spans), [])
        self.assertEqual(isolation.overlap(99, 101, spans), [1])
        self.assertEqual(isolation.overlap(130, 160, spans), [1])
        self.assertEqual(isolation.overlap(150, 320, spans), [])
        self.assertEqual(isolation.overlap(80, 400, spans), [1, 2])
        with self.assertRaises(ValueError):
            isolation.windows(observations, {0: [120], 3: [150], 2: [320]})

    def test_scalar_changes_keep_position_type_and_shape(self):
        diff = held_pairs.differences
        self.assertEqual(list(diff({"prefix": [64]}, {"prefix": [65]})), [("prefix[0]", 64, 65)])
        self.assertEqual(list(diff([1, 1], [1])), [None])
        self.assertEqual(list(diff({"k": 2}, {"x": 2})), [None])
        self.assertEqual(list(diff([1], [True])), [("[0]", 1, True)])

    def test_sensitive_pair_cannot_swap_ends_between_confirmations(self):
        def point(a, b):
            return dict(frame="M", raw_label="other", joint=0, joint_lo1=a, joint_hi1=a,
                        joint_lo2=b, joint_hi2=b)
        self.assertEqual(held_pairs.bounds(point(1.5, 1), point(1, 1.5))["sensitive"], 0)
        self.assertEqual(held_pairs.bounds(point(1.2, 1.5), point(1, 1))["sensitive"], 0)
        self.assertEqual(held_pairs.bounds(point(1, 1), point(1.4, 1.5))["certified_higher"], "b")

    def test_public_menus_are_linked_to_the_a100_sample(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            studies.compare(primary.PREVIOUS, dest)
            rows = primary.read(dest / "public_panels.csv")
            self.assertEqual(sum(int(t["frozen_panel"]) for t in rows), 17)
            self.assertEqual(sum(t["model_panel"] == "1" for t in rows), 8)
            points = primary.read(dest / "public_models.csv")
            self.assertEqual(len(points), 552)
            self.assertTrue(all(t["a100_status"] == t["rtx6000_ada_status"] for t in points))
            switches = primary.read(dest / "mixture_predictions.csv")
            self.assertEqual(len(switches), 8)
            self.assertEqual(sum(q["a100_confirmed"] == "1" for q in switches), 3)
            for q in primary.read(dest / "mixture_programs.csv"):
                self.assertEqual(q["a100_pct"], q["rtx6000_ada_pct"])
                self.assertEqual(q["a100_valid"] == "1", bool(q["a100_pct"]))

    def test_oriented_edge_is_compared_by_original_input_number(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = primary.read(primary.PREVIOUS / "rq2_edges.csv")
            first = raw[0]
            first["a"], first["b"] = first["b"], first["a"]
            first["start"], first["end"] = first["end"], first["start"]
            for a, b in (("a_ratio", "b_ratio"), ("label_a", "label_b")):
                first[a], first[b] = first[b], first[a]
            primary.write(root / "rq2_edges.csv", raw)
            items = list(studies.edges(root))
            self.assertEqual(len(items), 206)
            self.assertTrue(all(t["a100_left_ratio"] == t["rtx6000_ada_left_ratio"] for t in items))
            first["start"] += "_changed"
            primary.write(root / "rq2_edges.csv", raw)
            with self.assertRaises(AssertionError):
                list(studies.edges(root))

    def test_model_thresholds_and_missingness(self):
        self.assertEqual(models.label("local", 1.20, 1.21), "other")
        self.assertEqual(models.label("full", .99, 1.01), "inside")
        self.assertEqual(models.label("full", 1.01, 1.10), "unresolved")
        self.assertEqual(models.label("full", 1.01001, 1.10), "slower")
        with self.assertRaises(AssertionError):
            models.label("full", float("nan"), 2.)
        ok = dict(paired_stages="1", paired_endpoint="1", url="x", fingerprint="one")
        for side in models.SIDES:
            for stage in ("endpoint", *models.STAGES):
                ok[side + stage] = "slower"
        excluded = dict(fingerprint="two", paired_stages="0", paired_endpoint="0")
        result = list(models.summarize([ok, excluded], "later_models"))
        self.assertEqual(len(result), 4)
        self.assertTrue(all(r["count"] == r["total"] == r["prs"] == 1 for r in result))

    def test_review_objects_are_pinned(self):
        self.assertEqual({k: len(v) for k, v in lineage.pins().items()}, {
            "paddlegpu": 124, "flowgpu": 36, "pytorch": 9, "llama.cpp": 18, "onnxruntime": 20})
        self.assertEqual(len({s for group in lineage.FILES.values() for s in group}), 7)

    def test_review_text_accounts_for_symbols_separately(self):
        row = dict(pr="123", text="a" * 64, symbol="b" * 64, size="16", arch="89")
        other = dict(row, symbol="c" * 64)
        result = lineage.compare("x", [row], [other])
        self.assertEqual((result["device_sections"], result["symbol_differences"]), (1, 1))
        for key, value in (("size", "32"), ("text", "d" * 64), ("arch", "80"), ("pr", "321")):
            with self.assertRaises(AssertionError):
                lineage.compare("x", [row], [{**other, key: value}])
        with self.assertRaises(ValueError):
            lineage.compare("x", [row], [row, other])

    def test_offline_environment_keeps_the_compile_target(self):
        env = reports.environment(Path("/offline-tests"))
        for key in ("ATEN_ARCH", "ORT_ARCH", "GGML_ARCH", "FRAMEWORK_ARCH"):
            self.assertEqual(env[key], "89")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")

