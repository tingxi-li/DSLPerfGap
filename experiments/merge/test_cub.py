"""Offline contract checks. Fabricated durations are strictly local unit fixtures."""
import unittest
from collections import Counter
from itertools import product
import json

from .build import RESULTS
from .divisibility_report import paired_summary
from .radix_design import plan,windows
from .radix_evidence import verify
from . import radix_report as radix
from . import warp_report as warp


class RadixTests(unittest.TestCase):
    def test_cases(self):
        verify()
        rows=list(plan())
        self.assertEqual(Counter(r["panel"] for r in rows),radix.N)
        self.assertEqual(len(set((r["panel"],r["index"]) for r in rows)),708)
        for k in (8,16):
            cases=list(windows(k))
            self.assertEqual(len(set(cases)),18)
            self.assertEqual(sum(a==b for a,b,d in cases),8)
            self.assertNotIn((0,k,False),cases)
        for k,v in product((8,16,32),(0,32)):
            subset=[r for r in rows if r["panel"]=="controlled" and r["v"]==v and r["k"]==k and r["last"]==1]
            self.assertEqual(len(subset),8)
            self.assertEqual([r["n"]-r["threshold"] for r in subset[:3]],[-1,0,1])

    @staticmethod
    def obs(run):
        seq=[]
        for item in plan():
            if item["panel"]!="functional":
                continue
            width=item["last"]-item["first"]
            scale=140 if width==2 else 100
            arms=dict(aa=100,old=100,new=scale,parent=100,merge=scale,
                      old_full=100,new_full=80,parent_full=100,merge_full=80)
            sim=dict(samples={k:[v]*31 for k,v in arms.items()},order=[list(arms)]*31,
                     prep="evict",wall_s=.1,phase="direct")
            setup=dict(required={k:3 for k in arms},nodes={},elapsed=.2)
            axes=dict(item,n=140000+run,offset=0,run=run,requested=width)
            seq.extend(radix.effects(axes,sim,setup,1))
        return seq

    def test_interaction_is_paired(self):
        # A 40% local loss and 20% full-key improvement imply a 1.75x
        # ratio of ratios. An empty window is a 1.25x interaction only.
        rows=[x for j in range(3) for x in self.obs(j)]
        matched=list(radix.match(radix.summarize(rows,{})))
        self.assertEqual(len(matched),36)
        for m in matched:
            loss=m["requested"]==2
            self.assertEqual(m["strict"],loss)
            self.assertEqual(m["flip"],loss)
            self.assertAlmostEqual(m["interaction"],1.75 if loss else 1.25)
        out=list(radix.policy(matched))
        low,=[z for z in out if z["budget"]==2 and z["strategy"]=="low_bits"]
        self.assertEqual(json.loads(low["inputs"]),[2,20])
        self.assertEqual(low["located"],1)
        uniform,=[z for z in out if z["budget"]==1 and z["strategy"]=="uniform"]
        self.assertAlmostEqual(uniform["located"],sum(r["requested"]==2 for r in matched)/36)


class WarpTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(warp.N,552)
        for pr in warp.TYPES:
            grid=list(warp.cases(pr))
            case,=[r for r in grid if warp.is_target(pr,r)]
            self.assertEqual(case["rounds"],128)
            if pr==12665:
                self.assertEqual((case["b"],case["nvalid"]),(-2,17))
            if pr==13406:
                self.assertEqual(case["b"],8)
            negative={(c["op"],c["rounds"],c["nvalid"]) for c in grid if c["b"]==-1}
            treatment={(c["op"],c["rounds"],c["nvalid"]) for c in grid if c["b"]==-2}
            self.assertEqual(negative,treatment)

    def test_machine_code(self):
        s=warp.static(RESULTS)
        for typ in ("f32","f16","bf16"):
            for b in (3,4,8,9):
                name=f"b{b}_128"
                def n(pr,arm):
                    return int(s[pr,typ,arm,name]["redux"])
                for old,new in (("old","new"),("old_g","new_g")):
                    self.assertEqual(n(11974,old),0)
                    self.assertEqual(n(11974,new),b if b<9 else 0)
                    self.assertEqual(n(13406,old),b if b<9 else 0)
                    self.assertEqual(n(13406,new),b if b<4 else 0)
                    self.assertEqual(n(11974,"new_tree"),0)
        for arm in ("old","new"):
            self.assertEqual(int(s[12665,"f32",arm,"prefix_128"]["redux"]),1)
            self.assertEqual(int(s[12665,"f32",arm,"segment_128"]["redux"]),0)

    def fixture(self,guard=135):
        p=11974
        j,c=next((i,c) for i,c in enumerate(warp.cases(p)) if c["b"]==8 and c["rounds"]==128)
        meta=warp.static(RESULTS)
        arms=dict(old=100,new=140,aa=100,old_g=100,new_g=guard,new_tree=100)
        for r in range(3):
            head=dict(kind="change",pr=p,run=r,revisions=warp.HISTORY[p],builds="unit",smoke=True)
            attrs=dict(pr=p,run=r,index=j,input_hash="1"*64,**c)
            events=[dict(kind="check",stage=stage,correct={k:True for k in arms if k!="aa"},
                         intact=True,ok=True,**attrs) for stage in ("initial","graph","timed")]
            events.extend([dict(kind="setup",elapsed=0,**attrs),
                           dict(kind="time",samples={k:[x]*31 for k,x in arms.items()},**attrs,
                                order=[list(arms)]*31,wall_s=.02,inner=1,prep="evict",phase="graph")])
            yield from warp.extract([{"kind":"env"},head,*events],meta,"unit",[],smoke=True)

    def test_guard(self):
        for scale in (135,100):
            entry,=warp.joint(warp.summarize(self.fixture(scale)))
            self.assertEqual(entry["harm"],1)
            self.assertEqual(entry["confirmed_loss"],int(scale==135))
            self.assertEqual(entry["restored_by_tree"],1)

    def test_divisibility_correctness(self):
        rows=[dict(cpg=4,offset=0,length=4096,width=16384,prep="repeat",baseline="fixed",
                   arm="omit",run=j,valid=1,ratio=2,lo=1.9,hi=2.1,old_us=40,new_us=80,
                   delta=40,cubin="a",pair_exact_vs_parent=int(j!=2)) for j in range(3)]
        entry,=paired_summary(rows)
        self.assertEqual(entry["valid"],1)
        self.assertEqual(entry["pair_exact_vs_parent"],0)


if __name__=="__main__":
    unittest.main()
