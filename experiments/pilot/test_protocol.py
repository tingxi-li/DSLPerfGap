"""Small deterministic tests for the decision rules, without GPU dependencies."""
import csv
import tempfile
import unittest
from pathlib import Path

from .budget_report import limits
from .extension_report import decision
from .external_report import classify, random_distribution, simulation
from .kv_report import interaction
from .literals import unpack
from .model_report import summary
from .report import ratio
from .shape_report import forecast
from .startup_report import cycles


def sample():
    cases = [dict(index=i, entry="repo/1/e0", name=f"case{i}", rows_rank=i, size_rank=i)
             for i in range(6)]
    data = {(i, run): dict(relative=.8 if i == 0 else 1.0, lo=.75 if i == 0 else .95, wall_s=1.)
            for i in range(6) for run in range(3)}
    return cases, data


class RuleTests(unittest.TestCase):
    def test_decode_constant_copy(self):
        program = """def triton_poi_fused__to_copy_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.full([1], 20, tl.int64)
    tmp4 = tl.where(tmp2, tmp3, tmp1)
    tl.store(out_ptr0 + (x2), tmp4, xmask)"""
        self.assertEqual(unpack(program), (20, 1, 1)*256)
        with self.assertRaises(ValueError):
            unpack(program.replace("tl.full([1], 20, tl.int64)", "tl.load(in_ptr + xindex)"))

    def test_paired_layout_interaction(self):
        d = interaction(dict(key=[10, 11, 12], both=[14, 13, 11],
                             hybrid=[7, 8, 9], new=[11, 10, 20]))
        self.assertEqual(d["v_old_us"], 2)
        self.assertEqual(d["v_new_us"], 4)
        # Median of the paired differences, not difference of medians.
        self.assertEqual(d["interaction_us"], 0)
        self.assertEqual(d["code_old_v_us"], -3)

    def test_amortization_units_and_no_payback(self):
        self.assertEqual(cycles(.00625, 2000), 4)
        self.assertEqual(cycles(-.1, 2000), 0)
        self.assertIsNone(cycles(.00625, 0))
        self.assertIsNone(cycles(.00625, -1))

    def test_unfinished_comparison_is_charged_but_not_detected_in_time(self):
        tests = [dict(valid=True, elapsed_s=.4, relative=1.20, confirmed=False, workload="a"),
                 dict(valid=True, elapsed_s=1.1, relative=1.3, confirmed=True, workload="b"),
                 dict(valid=True, elapsed_s=4., relative=.5, confirmed=False, workload="c")]
        late = limits(tests, 1, True)
        self.assertEqual((late["started"], late["finished"]), (2, 1))
        self.assertEqual(late["extra_s"], .5)
        self.assertFalse(late["caught"])
        self.assertTrue(late["eventual"] and late["localized_final"])
        self.assertTrue(limits(tests, 1.5, True)["caught"])
        self.assertFalse(limits(tests, .4, True)["eventual"])
        self.assertTrue(limits(tests, "one", True)["missed"])

    def test_invalid_and_unconfirmed_alarms(self):
        tests = [dict(valid=False, elapsed_s=.2, workload="a"),
                 dict(valid=True, elapsed_s=.2, relative=1.4, confirmed=False, workload="b")]
        prefix = limits(tests, 5, False)
        self.assertTrue(prefix["invalid_in_time"])
        self.assertFalse(prefix["false_alarm"])
        self.assertTrue(limits(tests[1:], 5, False)["false_alarm"])
        wrong_test = limits(tests[1:], 5, True)
        self.assertTrue(wrong_test["caught"])
        self.assertFalse(wrong_test["localized"])

    def test_extension_does_not_switch_baseline_or_admission(self):
        cases = [dict(entry="r/0/e0", group="omitted", development=str(i == 0),
                      name=f"w{i}", index=i) for i in range(3)]
        prior = dict(development="w0", dev_baseline="compile", admit="True", harmful="False")
        obs = {(i, j): dict(elapsed_s=.1, compile_valid=True, direct_valid=True,
                            compile_relative=2., compile_lo=1.8, direct_relative=2., direct_lo=1.8)
               for i in range(3) for j in range(3)}
        obs[1, 1]["compile_valid"] = False
        obs[2, 2]["compile_lo"] = 1.2
        item, details = decision(cases, obs, prior, "preferred")
        self.assertTrue(item["admit"])
        self.assertFalse(item["repeat_admit"] or item["new_pr"])
        self.assertFalse(details[1]["valid"])
        self.assertEqual((item["covered"], item["confirmed"], item["alarms"]), (1, 0, 1))
        obs[2, 2]["compile_lo"] = 1.3
        entry, _ = decision(cases, obs, prior, "preferred")
        self.assertTrue(entry["new_pr"])
        prior["harmful"] = "True"
        self.assertFalse(decision(cases, obs, prior, "preferred")[0]["new_pr"])

    def test_short_series_can_fall_back_before_its_own_gate(self):
        cases = [dict(entry="r/0/e0", group="short", development=str(i == 0),
                      name=f"w{i}", index=i) for i in range(2)]
        obs = {(i, j): dict(elapsed_s=.1, compile_valid=True, direct_valid=True,
                            compile_relative=2., compile_lo=1.8,
                            direct_relative=.75 if i == 0 else 1.4, direct_lo=.7 if i == 0 else 1.3)
               for i in range(2) for j in range(3)}
        self.assertFalse(decision(cases, obs, None, "preferred")[0]["admit"])
        obs[1, 0]["compile_valid"] = False
        item, _ = decision(cases, obs, None, "preferred")
        self.assertEqual(item["baseline"], "direct")
        self.assertTrue(item["admit"] and item["new_pr"])
        obs[1, 1]["direct_valid"] = False
        item, _ = decision(cases, obs, None, "preferred")
        self.assertFalse(item["eligible"])
        self.assertIsNone(item["admit"])

    def test_frequency_and_single_site_forecasts_are_distinct(self):
        groups = [dict(index=0, names=["a"], evict=dict(source=4, target=12), winner="source"),
                  dict(index=1, names=["b", "c", "d"], evict=dict(source=5, target=2), winner="target")]
        self.assertEqual(forecast(groups, "one_new", "one", "evict"), 8)
        self.assertEqual(forecast(groups, "all_new", "all", "evict"), -1)
        self.assertEqual(forecast(groups, "lookup", "all", "evict"), -9)

    def test_distinct_workloads_cannot_confirm_each_other(self):
        cases, data = sample()
        data[2, 1].update(relative=5, lo=4.)
        data[3, 2].update(relative=3, lo=2.)
        data[4, 1].update(relative=3, lo=1.2)
        data[4, 2].update(relative=3, lo=1.9)
        data[4, 0].update(relative=1.2)
        pr, rest = classify(cases, data, 1.25, 1.2)
        self.assertTrue(pr["admit"] and pr["repeat_admit"])
        self.assertFalse(pr["harmful"])
        self.assertFalse(any(r["flag"] for r in rest))

    def test_primary_admission_uses_only_the_screen(self):
        cases, data = sample()
        data[0, 1].update(relative=2.0, lo=1.9)
        data[1, 0].update(relative=1.4)
        data[3, 1].update(relative=1.9, lo=1.5)
        data[3, 2].update(relative=2.0, lo=1.8)
        pr, rest = classify(cases, data, 1.1, 1.2)
        self.assertTrue(pr["admit"] and pr["harmful"])
        self.assertFalse(pr["repeat_admit"])
        self.assertEqual(pr["worst"], 1.9)
        self.assertEqual(pr["worst_workload"], "case3")
        # An alarm on a different workload does not localize the confirmed case.
        self.assertEqual(simulation(rest, "minimum", "one"), (1., 1., 1., 0.))
        self.assertEqual(simulation(rest, "random", "one"), (1., 1., .2, 0.))
        self.assertEqual(simulation(rest, "all", "one"), (5., 5., 1., 0.))

    def test_stop_before_overrun_or_after_alarm(self):
        cases, data = sample()
        data[1, 0].update(wall_s=20.)
        for run in (0, 1, 2):
            data[2, run].update(relative=1.4, lo=1.3)
        _, rest = classify(cases, data, 1.1, 1.2)
        self.assertEqual(simulation(rest, "few_rows", 5), (0., 0., 0., 0.))
        self.assertEqual(simulation(rest, "few_rows", 21), (21., 2., 1., 1.))
        self.assertEqual(simulation(rest, "next_largest", 5), (4., 4., 1., 1.))
        self.assertEqual(simulation(rest, "none", 5), (0., 0., 0., 0.))
        self.assertEqual(simulation(rest, "all", 5), (24., 5., 1., 1.))

    def test_exact_random_distribution(self):
        rows = [dict(policy="random", budget="one", harmful=harmful, flag=p, exact=q)
                for harmful, p, q in ((True, .2, 0.), (True, .4, .2), (False, .5, 0.))]
        with tempfile.TemporaryDirectory() as directory:
            random_distribution(Path(directory), rows)
            with (Path(directory) / "random_policy.csv").open() as f:
                masses = {(r["outcome"], int(r["count"])): float(r["probability"])
                          for r in csv.DictReader(f) if r["budget"] == "one"}
        self.assertEqual(masses["detected", 2], .08)
        self.assertEqual(masses["detected", 0], .48)
        self.assertEqual(masses["same_workload", 1], .2)
        self.assertEqual(masses["false_alarm", 1], .5)

    def test_paired_ratios_are_not_ratios_of_medians(self):
        self.assertEqual(ratio([10., 1., 400.], [1., 10., 40.])[0], 10.)

    def test_model_requires_two_admissions_validity_and_clean_aa(self):
        rows = [dict(model="m", tokens=n, site="op", phase="random", tolerance="protocol",
                     gate=1.1, admitted=True, held_ok=True, pick="candidate", lo=1.013, hi=1.019,
                     aa_lo=.997, aa_hi=1.003, relative=1.015, module_ratio=1.1, regret=.01)
                for n in range(16) for _ in range(2)]
        rows[0]["admitted"] = False
        rows[2]["held_ok"] = False
        rows[4]["aa_hi"] = 1.011
        rows[6]["lo"] = 1.010
        small, main, large = list(summary(rows))
        self.assertEqual(main["both_admit"], 15)
        self.assertEqual(main["confirmed_both"], 12)
        self.assertEqual(small["confirmed_both"], 13)
        self.assertEqual(large["confirmed_both"], 0)


if __name__ == "__main__":
    unittest.main()
