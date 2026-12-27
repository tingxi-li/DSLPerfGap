"""The sampler's call count should never replace a dimension in a summary."""
from unittest import TestCase

from .parallel_report import check_spec


class ParallelTags(TestCase):
    def test_tags_by_kind(self):
        spec = dict(outer=1, n=4097, inner=256)
        for kind in ("plan","input","check","layout"):
            check_spec(dict(spec, kind=kind), spec)
            with self.assertRaises(AssertionError):
                check_spec(dict(spec, kind=kind, inner=1), spec)
        check_spec(dict(spec, kind="time", inner=1), spec)
        with self.assertRaises(AssertionError):
            check_spec(dict(spec, kind="time"), spec)
        self.assertEqual(spec["inner"], 256)

    def test_dimensions_retained_on_time(self):
        spec = dict(index=8, outer=1, n=1024, inner=128, shape=[1024,128], axis=0)
        timing = dict(spec, inner=1, kind="time")
        check_spec(timing, spec)
        for k in ("index", "outer", "n", "shape", "axis"):
            with self.assertRaises(AssertionError):
                check_spec(dict(timing, **{k:None}), spec)
