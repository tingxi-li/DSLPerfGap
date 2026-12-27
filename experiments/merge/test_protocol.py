"""CPU-only protocol tests. No CUDA, models, upstream checkout or timings needed."""
import itertools
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import unittest

import numpy as np

from .analyze import schema
from .audit import protocols
from .execute import ALL, complete
from .graph_report import cluster
from .orders import prefix
from .policies import FIXED, POLICIES
from .stats import bound, lower_rank, pair


class ProtocolTests(unittest.TestCase):
    def test_design(self):
        prs = set()
        for arm, total, n in [("cohort", 60, 642), ("dispatch", 6, None),
                              ("history", 34, 442), ("lineage", 14, 182)]:
            groups, grid = schema(arm)
            self.assertEqual(len(groups), total)
            if n is not None:
                self.assertEqual(sum(map(len, grid.values())), n)
            self.assertEqual(set(grid), set(groups))
            for i, values in grid.items():
                link = groups[i]["url"].lower()
                self.assertNotIn(link, prs)
                prs.add(link)
                ids = sorted(values)
                dev = next(iter(values))
                for p in FIXED:
                    self.assertEqual(int(values[dev][p]), 0)
                    self.assertEqual(sorted(int(x[p]) for x in values.values()), list(range(len(ids))))
                for p, r in itertools.product(POLICIES, range(3)):
                    rows = prefix(arm, i, p, r)
                    self.assertEqual(rows[0], values[dev])
                    self.assertEqual(len({int(x["index"]) for x in rows}), min(3, len(ids)))
                    if p != "uniform":
                        self.assertEqual([int(x[p]) for x in rows], list(range(len(rows))))

    def test_protocol_sources_available(self):
        self.assertGreater(len(list(protocols())), 40)
        self.assertEqual(len(ALL), 65)

    def test_resume(self):
        with TemporaryDirectory() as d:
            f = Path(d)/"run.jsonl.gz"
            self.assertFalse(complete(f, False))
            with gzip.open(f, "wt") as w:
                for k in ["env", "hardware", "timer", "done"]:
                    r = {"kind": k}
                    if k in ("hardware", "timer"):
                        r.update(smoke=True)
                    print(json.dumps(r), file=w)
            self.assertTrue(complete(f, True))
            self.assertRaises(ValueError, complete, f, False)

    def test_clusters(self):
        for v in [[.4], [1., 7.], [1., 2., 4.], [10., 1., 16., -1., 1., 2.]]:
            x = np.array(list(itertools.product(v, repeat=len(v))))
            target = np.quantile(np.median(x, axis=1), [.025, .975], method="inverted_cdf")
            mid, lo, hi = cluster(v)
            self.assertEqual(mid, np.median(v))
            np.testing.assert_array_equal([lo, hi], target)

    def test_lower(self):
        for n, m in itertools.product((1, 7, 11, 21, 31), (1, 12, 100, 4000)):
            rank = lower_rank(n, m)
            mass = sum(math.comb(n, k) for k in range(rank))/2**n
            self.assertLessEqual(mass, .05/m)
            self.assertGreater(mass+math.comb(n, rank)/2**n, .05/m)
            self.assertEqual(bound(range(n), m), rank-1 if rank else None)

    def test_pairing(self):
        x = [1, 2, 10]
        y = [4, 1, 10]
        info = pair(x, y)
        self.assertEqual(info["ratio"], 1)
        self.assertEqual(info["delta"], 0)
        self.assertNotEqual(info["ratio"], info["new_us"]/info["old_us"])
        self.assertRaises(AssertionError, pair, x, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
