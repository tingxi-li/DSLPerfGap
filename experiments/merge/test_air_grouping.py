"""The direct and graph samples in a given block must share their inputs."""
from itertools import product
from unittest import TestCase

from .air_test_report import validate


def manifest():
    source = dict(kind="config", run=0, base_seed=1004109000, smoke=False,
                  test="3e4713703345d01abace9ee84d52d32e8de271b73e93704c8c96d2d9fe49802d")
    yield source
    for _ in range(72):
        yield dict(kind="assertion")
    for distribution, fixed, phase, j in product(("uniform", "normal"), (0, 1), ("direct", "graph"), range(10)):
        seed = 42 if fixed else source["base_seed"]+j
        yield dict(kind="input", seed=seed, block=j, phase=phase, fixed=fixed,
                   distribution=distribution, hash=str((distribution, seed)))


class AirInputTests(TestCase):
    def test_distinct_blocks(self):
        inputs = validate(list(manifest()))
        self.assertEqual(len(inputs), 80)

    def test_missing_pair(self):
        cases = list(manifest())
        cases[-1]["phase"] = "direct"
        with self.assertRaises(AssertionError):
            validate(cases)

    def test_wrong_block(self):
        cases = list(manifest())
        cases[-1]["block"] = 11
        with self.assertRaises(AssertionError):
            validate(cases)

    def test_changed_hash(self):
        cases = list(manifest())
        cases[-1]["hash"] = "mismatched"
        with self.assertRaises(AssertionError):
            validate(cases)
