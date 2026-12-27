from collections import Counter
from unittest import TestCase

from . import mix_decode_design as design
from .backend_check import expect
from .design import read
from .mix_report import priors


class TestDecodeGroups(TestCase):
    def test_decode(self):
        self.assertEqual(len(design.validate()),96)
        self.assertEqual([t["n"] for t in design.GRID],[4096,65])
        for t in design.GRID:
            self.assertEqual(t["mode"],"decode")
            self.assertEqual(t["kv"],8)
            self.assertEqual(t["layers"],28)
            for name,split in (("old",4),("new",64),("aa",4)):
                self.assertEqual(expect(t,"full",name)["paged",8,split,1,0],28)
        self.assertEqual(int(priors(read(design.PRED))["q3"]["p"]*8),6)

    def test_assignment(self):
        seen=set()
        for r in range(3):
            for g in design.order("q3",r):
                tasks=list(design.trials("q3",r,g))
                seq=[a for t in tasks if t["k"]==5 and t["style"]=="spread" for a,k in t["sequence"] if k]
                self.assertEqual(Counter(seq),dict.fromkeys(range(8),5))
                seen.add(str(tasks))
        self.assertEqual(len(seen),12)
