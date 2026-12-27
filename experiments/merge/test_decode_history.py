"""D4 ledger, missing modes, repeated baselines and branch-specific recovery."""
import unittest

from .decode_history_check import probes
from .decode_history_design import (ALL,BLOCKS,MENU,PHASES,Published,
                                    geometry,schedule)
from .decode_history_report import contrasts,reported,summarize,variants
from .decode_history_source import FILE,audit
from .design import read


class DecodeHistoryTest(unittest.TestCase):
    def test_sources(self):
        z=read(FILE)
        q=audit(z)
        self.assertEqual(q["fix"]["attention"],q["v1.0.1"]["attention"])
        self.assertEqual(q["issue"]["attention"],q["orientation"]["attention"])
        self.assertEqual(q["parent"]["attention"],q["v1.0.0"]["attention"])
        q["orientation"]["parent_file"]=q["parent"]["attention"]
        with self.assertRaises(AssertionError):
            audit(z)

    def test_panel(self):
        self.assertEqual(len(ALL),47)
        self.assertEqual(len(schedule(0,["bf16"])),39)
        self.assertEqual(len(reported()),14)
        self.assertEqual(len(set(schedule(0,["bf16","fp8"]))),47)
        self.assertNotEqual(schedule(0,["bf16"]),schedule(1,["bf16"]))
        for c in ALL:
            a,z=geometry(c,108,"parent"),geometry(c,108,"fix")
            self.assertEqual(a["stride"],0)
            self.assertEqual(a["width"],a["cap"])
            self.assertEqual(a["live"],z["live"])
            self.assertEqual(geometry(c,108,"landed"),z)
            self.assertEqual(geometry(c,108,"zz"),z)
        for b in (1,4,16,64,256):
            q=Published(b,"bf16")
            self.assertEqual(q.requested(108),4 if b==256 else 8)
            self.assertEqual(geometry(q,108,"orientation")["stride"],0)
        for b in (4,16,64):
            q=Published(b,"fp8",36)
            self.assertEqual(geometry(q,108,"orientation")["stride"],32)
            self.assertEqual(q.live(108),36)

    def test_skip_is_not_zero(self):
        rows=[dict(cache=t,kind="probe",errors={},passed=True) for t in ("bf16","fp8")]
        self.assertEqual(probes(rows,0)[0],["bf16","fp8"])
        rows[1].update(errors={"fix":{"name":"ValueError","detail":"fp8 unsupported"}},passed=False)
        supp,c=probes(rows,0)
        self.assertEqual(supp,["bf16"])
        self.assertEqual(sum(q["usable"] for q in c),5)
        self.assertEqual(sum(q["compiled"] for q in c),9)

    def test_contrasts(self):
        self.assertEqual(len(variants("net")),4)
        self.assertEqual(len(variants("patch")),2)
        self.assertEqual(len(variants("since")),2)
        self.assertEqual(len(variants("parent_copy")),1)
        c=Published(16,"bf16")
        for drift in (0,2):
            cases=[]
            for r in range(3):
                x={k:[10.]*BLOCKS for k in MENU}
                for p in PHASES:
                    x[p,"landed"]=[16.]*BLOCKS
                    x[p,"inkling"]=[16.]*BLOCKS
                    x[p,"orientation"]=[16.]*BLOCKS
                if r==2:
                    x["both","zz"]=[10.+drift]*BLOCKS
                cases.extend(contrasts(r,c,108,x,1))
            out={(z["phase"],z["contrast"]):z for z in summarize(cases)}
            for p in PHASES:
                ok=int(not drift or p=="stage1")
                self.assertEqual(out[p,"change"]["loss"],ok)
                self.assertEqual(out[p,"patch"]["gain"],ok)
                self.assertEqual(out[p,"net"]["within5"],ok)
                self.assertEqual(out[p,"net"]["stable"],ok)
                self.assertEqual(out[p,"orientation"]["within5"],ok)
                self.assertEqual(out[p,"change"]["ratio"],1.6)


if __name__=="__main__":
    unittest.main()
