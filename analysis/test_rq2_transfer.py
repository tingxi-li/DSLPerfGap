"""Independent small-grid checks for rq2_transfer.py (python -m unittest analysis.test_rq2_transfer)."""
from itertools import combinations, permutations, product
from statistics import mean
import unittest

from analysis.rq2_transfer import audit, replay, signature


def exhaustive(cases, budget, unseen):
    anchor, *other = cases
    outcome = []
    for keys in permutations(r[0] for r in other):
        grouped = [anchor] + [(k, *r[1:]) for k, r in zip(keys, other)]
        harmful = {r[0] for r in grouped if r[2] == "harm"}
        lost = sum(r[2] == "gain" and r[0] in harmful for r in grouped)
        kept, protected = [], []
        for ids in combinations(range(1, len(grouped)), budget):
            probes = [anchor] + [grouped[i] for i in ids]
            for i, (key, _, label, _) in enumerate(grouped[1:], 1):
                if i in ids:
                    continue
                screens = [r[1] for r in probes if r[0] == key]
                new = max(screens) <= 1.20 if screens else unseen == "new"
                if label == "gain":
                    kept.append(new)
                elif label == "harm":
                    protected.append(not new)
        outcome.append((lost, mean(kept), mean(protected)))
    return outcome[0], [mean(col) for col in zip(*outcome)]


class TransferTest(unittest.TestCase):
    def test_signature_does_not_read_tensor_values_or_store_an_address(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional torch adapter")
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        a = signature({"x": x, "args": (3, True)}, "direct")
        b = signature({"args": (3, True), "x": x.flip(0)}, "direct")
        self.assertEqual(a, b)
        self.assertNotIn(str(x.data_ptr()), a["layout"])
        c = signature({"x": torch.empty(4, 3).T, "args": (4, True)}, "graph")
        self.assertEqual(a["shape"], c["shape"])
        for field in ("layout", "options", "mode"):
            self.assertNotEqual(a[field], c[field])
        with self.assertRaises(TypeError):
            signature((x, object()), "graph")

    def test_closed_form_matches_all_subsets_and_key_permutations(self):
        # Include an inaccurate alarm, a miss, a matching dev key and a singleton.
        data = [(("a",), .7, "gain", True), (("b",), 1.4, "gain", False),
                (("b",), 1.6, "harm", False), (("a",), 1.1, "harm", False),
                (("c",), .8, "gain", False), (("b",), 1.2, "other", False)]
        for budget, default in product(range(5), ("old", "new")):
            raw, random = exhaustive(data, budget, default)
            got = replay(data, 1, budget, default)
            self.assertEqual(audit(data, 1)["forced_lost_gains"], raw[0])
            self.assertAlmostEqual(got["random_lost"], random[0])
            for prefix, ref in (("", raw), ("random_", random)):
                self.assertAlmostEqual(got[prefix+"retained"] / got["gain"], ref[1])
                self.assertAlmostEqual(got[prefix+"avoided"] / got["harm"], ref[2])

    def test_more_fields_can_remove_conflict_without_covering_new_inputs(self):
        data = [(("x", "direct"), .7, "gain", True),
                (("y", "direct"), 1.5, "harm", False),
                (("y", "graph"), .7, "gain", False)]
        self.assertEqual(audit(data, 1)["forced_lost_gains"], 1)
        self.assertEqual(audit(data, 2)["forced_lost_gains"], 0)
        self.assertEqual(replay(data, 2, 1, "old")["covered"], 0)
