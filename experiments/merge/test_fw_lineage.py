"""Tamper checks and source sensitivity of the 40 historical bindings."""
from tempfile import TemporaryDirectory
from unittest import TestCase

from .fw_lineage import (INPUT,ELF,PARTS,HERE,Path,read,write_csv,compare,gitsha)


class TestLineage(TestCase):
    def test_identity(self):
        self.assertEqual(gitsha(b""),"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        cases,objects=compare()
        self.assertEqual(len(cases),40)
        self.assertEqual(sum(x["base_parent"] for x in cases),12)
        self.assertEqual(sum(x["base_ancestor"] for x in cases),28)
        self.assertEqual(sum(x["exact_files"] for x in cases),35)
        self.assertEqual({x["pr"] for x in cases if not x["exact_source"]},{32396,38992})
        self.assertEqual([(x["pr"],x["side"],x["changed"]) for x in objects],
                         [(32396,"old",11),(32396,"new",11),(38992,"new",0)])

    def tamper(self,filename,field,value):
        with TemporaryDirectory() as folder:
            for name in (INPUT,ELF,PARTS):
                rows=read(HERE/name)
                if name==filename:
                    self.assertNotEqual(rows[0][field],value)
                    rows[0][field]=value
                write_csv(Path(folder)/name,rows)
            with self.assertRaises(AssertionError):
                compare(Path(folder))

    def test_landing_parent(self):
        self.tamper(INPUT,"parents","0"*40)

    def test_substitution(self):
        self.tamper(INPUT,"source","a"*64)

    def test_rebuild(self):
        self.tamper(ELF,"host","a"*64)

    def test_device(self):
        self.tamper(PARTS,"text","a"*64)
