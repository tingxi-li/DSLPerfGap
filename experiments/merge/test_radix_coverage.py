"""Guard the complete build grid including the historical 32-bit controls."""
import unittest
from .build import HERE, RESULTS
from .design import read
from .radix_build import PR, tag, tasks


class BuildGrid(unittest.TestCase):
    def test_generation(self):
        required=set()
        for x in read(HERE/"radix_grid.csv"):
            if x["panel"]=="functional":
                continue
            versions=("old","new") if x["panel"]=="reported" else tuple(PR)
            for rev in versions:
                required.add((PR[rev],tag(x["k"],x["o"])))
        found=[(sha,name) for sha,name,*_ in tasks()]
        self.assertEqual(len(found),16)
        self.assertEqual(set(found),required)

    def test_archive(self):
        if not (RESULTS/"radix_builds.csv").exists():
            self.skipTest("No measured manifest in this copy")
        rows=read(RESULTS/"radix_builds.csv")
        self.assertEqual(len(rows),80)
        self.assertEqual({(r["commit"],r["binary"]) for r in rows},
                         {(sha,name) for sha,name,*_ in tasks()})
        self.assertTrue(all(r["onesweep"]=="1" for r in rows if r["k"]=="32"))
