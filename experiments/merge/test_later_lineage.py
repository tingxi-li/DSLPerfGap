"""Repository, binding and CUDA-identity invariants of later cohorts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .later_lineage import PIN,BINDINGS,compare,read,write_csv
from .later_lineage_text import pad_lines,verify_objects,verify_pad
from .later_lineage_ggml import verify_text


class LaterSources(TestCase):
    def test_references(self):
        cases=compare()
        self.assertEqual(len(cases),52)
        self.assertEqual(sum(t["common"] for t in cases),2)
        self.assertEqual([sum(t[k] for t in cases) for k in ("primary","listed","scope","generated")],
                         [49,47,39,40])
        self.assertEqual({int(t["pr"]) for t in cases if not t["primary"]},{33137,151917,152380})
        self.assertEqual({int(t["pr"]) for t in cases if t["listed"]!=t["primary"]},{7592,13641})

    def test_bindings(self):
        out=verify_objects()
        self.assertEqual(len(out),6)
        self.assertEqual(sum(t["measured_n"] for t in out),84)
        self.assertEqual({t["pr"] for t in out if not t["same_device"]},{151917})

    def test_padding(self):
        x=("a\n"*38+"    fastAtomicAdd(self_data_start, index, numel, *src_data, true);\n"*2)
        self.assertEqual(pad_lines(x).split(),x.split())
        self.assertEqual(len(pad_lines(x))-len(x),4)
        with self.assertRaises(AssertionError):
            pad_lines("b\n"+x)
        self.assertEqual(sum(t["sections"] for t in verify_pad()),11)
        self.assertEqual(sum(t["restored"] for t in verify_pad()),11)

    def test_changed_sha(self):
        with TemporaryDirectory() as folder:
            for f,field in ((PIN,"revision"),(BINDINGS,"source")):
                with self.subTest(name=f.name):
                    rows=read(f)
                    rows[0][field]="9"*len(rows[0][field])
                    changed=Path(folder)/f.name
                    write_csv(changed,rows)
                    with self.assertRaises(AssertionError):
                        compare(**{("pin" if f==PIN else "units"):changed})

    def test_ggml(self):
        arms=verify_text()
        self.assertEqual(len(arms),20)
        self.assertEqual(len({t["pr"] for t in arms}),9)
        self.assertEqual([(t["pr"],t["side"]) for t in arms if t["unit"]!=t["op"]],
                         [("28713","old"),("28713","new")])
