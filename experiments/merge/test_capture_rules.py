"""Unsupported capture rows do not disappear from the original sampling frame."""
from collections import Counter
import unittest

from .ggml_design import inputs,phases
from .ggml_report import plan,panels,compare_published


class CaptureExclusions(unittest.TestCase):
    def test_shape_selection(self):
        missing=[x for x in inputs(28713) if phases(x)==("direct",)]
        self.assertEqual(len(missing),75)
        self.assertEqual([x["index"] for x in missing if x["core"]],[14,15,16])
        self.assertTrue(all(x["rows"]>1 and x["n"]>1024 for x in missing))
        self.assertIn(138,[x["index"] for x in missing])

    def test_withdrawal(self):
        records=[dict(**r,phase="direct",valid=0) for group in plan().values() for r in group]
        groups,choices=panels(records)
        self.assertFalse(choices)
        gates=[r for r in groups if r["gate"]=="anchor"]
        self.assertEqual(len(gates),9)
        self.assertTrue(all(x["primary"]==0 and x["harm"] is None for x in gates))
        table=list(compare_published(records))
        self.assertTrue(all(x["valid"]==0 for x in table))
        self.assertEqual(Counter(x["pr"] for x in records)[18930],19)


if __name__=="__main__":
    unittest.main()
