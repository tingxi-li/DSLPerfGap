import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .checkpoint_layout import ranges
from .checkpoint_report import info,observed,trigger,compare


class FilePlacementTest(unittest.TestCase):
    def test_residue(self):
        self.assertEqual(trigger(None,0),"unknown")
        self.assertEqual(trigger(0,2),"subelement")
        self.assertEqual(trigger(4,8),"exposed")
        self.assertEqual(trigger(0,0),"aligned")

    def test_offsets(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"test"
            for start in (4,3,5):
                q=json.dumps({"x":{"data_offsets":[0,4]},"y":{"data_offsets":[start,8]}}).encode()
                f.write_bytes(len(q).to_bytes(8,"little")+q+b"12345678")
                if start==4:
                    self.assertEqual(ranges(f)[1],len(q)+8)
                else:
                    with self.assertRaises(AssertionError):
                        ranges(f)

    def test_alignment_counts(self):
        z=[dict(packed="exposed",file="aligned",shared=1,same_offset=1),
           dict(packed="aligned",file="exposed",shared=1,same_offset=1)]
        f=compare(z,"file")
        self.assertEqual((f["same_total"],f["same_set"],f["all_flip"]),(1,0,1))
        z[1]["file"]="subelement"
        f=compare(z,"file")
        self.assertEqual((f["eligible"],f["all_flip"]),(1,0))

    def test_record(self):
        x=list(info())
        self.assertEqual(len(x),27)
        self.assertEqual(sum(len(s) for f,s in x if f["status"]=="inspected"),len(list(observed())))
