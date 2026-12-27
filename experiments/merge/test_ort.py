from collections import Counter
from unittest import TestCase

from .ort_design import OPS,arms,grid,public,sequence,verify
from .ort_preflight import validate
from .ort_report import PHASES,condense,screen
from .policies import FIXED


class OnnxTests(TestCase):
    def test_inputs(self):
        self.assertEqual(verify(),(580,32))
        self.assertEqual((len(OPS),len(set(OPS.values()))),(20,12))
        self.assertEqual(len(public()),9)
        self.assertEqual(len(public()[11053]),18)
        for pr in OPS:
            rows=grid(pr)
            self.assertTrue(rows[0]["dev"])
            self.assertEqual([r["index"] for r in rows if r["core"]],list(range(17)))
            self.assertFalse(any(x["public"] for x in rows[1:17]))
            for order in FIXED:
                self.assertEqual(sorted(r[order] for r in rows if r["core"]),list(range(17)))
            for x in rows:
                parent=rows[x["source_id"]]
                self.assertEqual(parent["offset"],0)
                self.assertEqual(parent["shape"],x["shape"])
                self.assertEqual(parent["opt"],x["opt"])
                self.assertEqual(parent["extra"],x["extra"])
        for r in range(3):
            seen=Counter()
            for x in sequence(r):
                self.assertEqual(x["dev"],int(seen[x["pr"]]==0))
                seen[x["pr"]]+=1
            self.assertEqual(set(seen),set(OPS))

    def test_dispatch(self):
        row=grid(12175)[0]
        def path(kind):
            return [{"kind":0,"kernel":kind,"grid":[8,1,1],"block":[256,1,1],"status":0}]
        heads={a:path("SplitSameSplitDim" if a=="new" else "Split") for a in arms(row)}
        validate(row,heads)
        mismatch=dict(heads,old=heads["new"],aa=heads["new"])
        with self.assertRaises(AssertionError):
            validate(row,mismatch)
        for revision in ("old","new"):
            mask=grid(4012)[0]
            info={a:path("OneHot") for a in arms(mask)}
            info[revision].append({"kind":2})
            if revision=="new":
                validate(mask,info)
            else:
                with self.assertRaises(AssertionError):
                    validate(mask,info)

    def test_confirm(self):
        q=grid(2624)[0]
        base=dict(pr=2624,index=0,phase="graph",relation="primary",seconds=1.,prefix="abc",valid=1,
                  left="old",right="new",aa=1.,aalo=.99,stable=1,old_us=10.,new_us=14.,
                  ratio=1.4,lo=1.35,hi=1.5,delta=4.,delta_lo=3.5,strict_lo=1.25)
        group=[dict(base,run=r) for r in range(3)]
        row,=condense([q],group)
        self.assertEqual((row["robust"],row["alarm"]),(1,1))
        group[0].update(lo=.6,ratio=.8)
        group[1].update(strict_lo=1.15)
        row,=condense([q],group)
        self.assertEqual((row["harmed"],row["adjusted"],row["robust"],row["alarm"]),(1,0,0,0))
        group[2].update(lo=1.20)
        row,=condense([q],group)
        self.assertFalse(row["harmed"])

    def test_one_invalid_rejects_whole_gate(self):
        rows=[dict(x,phase=PHASES[0],ratio0=.8,ratio1=.9,ratio2=1.0,
                   valid=int(x["index"]!=3)) for x in grid(2624)]
        result,held=screen(rows,"dev",{2624:1})
        self.assertEqual(len(held),16)
        self.assertTrue(result["passed0"])
        self.assertFalse(result["primary"])
        self.assertIsNone(result["harm"])
