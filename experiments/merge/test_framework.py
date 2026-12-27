from collections import Counter
from math import comb
from unittest import TestCase
from .framework_check import signature,validate
from .framework_design import POLICIES,grid,source_notes,verify
from .framework_report import FAMILY,annotate,collapse,compare,labels,matched,policy_cases
from .stats import lower_rank


def trials(c,r=(1.15,1.4,1.5)):
    result=[]
    for j,ratio in enumerate(r):
        z=compare([10.]*31,[ratio*10]*31)
        result.append(dict(group="test",phase="graph",pr=c["pr"],index=c["index"],run=j,valid=1,error="",
            ordinary=1,distribution=1,duplicate=1,aa=1.,aa_lo=1.,stable=1,aa_us=0.,
            trace_old="same",trace_aa="same",trace_new="same",full_new="x",full_old="x",
            setup_s=1.,wall_s=2.,cost_s=3.,**z,**{"other_"+k:v for k,v in z.items()}))
    return result


def values(pr):
    return [collapse(c,trials(c,(.7,)*3 if c["dev"] else (1.,)*3)) for c in grid(pr)]


class FrameworkTests(TestCase):
    def test_frame(self):
        all_cases=verify()
        self.assertEqual(len(all_cases),900)
        public=Counter()
        types=Counter()
        for note in source_notes():
            public[note["kind"]]+=note["matched"]
            types[note["kind"]]+=1
            rows=grid(note["pr"])
            self.assertEqual(len(rows[:17]),17)
            self.assertTrue(rows[0]["dev"])
            self.assertFalse(any(t["public"] for t in rows[1:17]))
            self.assertTrue(all(t["core"] for t in rows[:17]))
            self.assertFalse(any(t["core"] for t in rows[17:]))
            for policy in POLICIES:
                self.assertEqual(sorted(u[policy] for u in rows[:17]),list(range(17)))
            for t in rows:
                for k in ("m","n","t","inner"):
                    self.assertEqual(rows[t["source_id"]][k],t[k])
        self.assertEqual(public,Counter(pair=90,shape=46,flag=35,variant=9))
        self.assertEqual(types,Counter(pair=11,shape=4,flag=2,variant=1,proxy=22))

    def test_signature(self):
        def f(i,s=0):
            return dict(kind=0,grid=[i,1,1],block=[512,1,1],shared=s,kernel="foo",status=0)
        self.assertEqual(signature([f(2)]),signature([f(256)]))
        self.assertNotEqual(signature([f(2)],True),signature([f(256)],True))
        self.assertNotEqual(signature([f(2)]),signature([f(2,1)]))
        p=grid(65711)[0]
        y=dict(f(1),block=[128,1,1])
        a=dict(new=[f(1)],old=[y],aa=[y])
        validate(p,a)
        with self.assertRaises(AssertionError):
            validate(p,dict(a,aa=[f(1)]))

    def test_screen_independent_of_label(self):
        c=grid(45312)[1]
        self.assertEqual(FAMILY,21600)
        self.assertGreater(lower_rank(31,FAMILY),0)
        q=trials(c)
        row=collapse(c,q)
        self.assertEqual((row["alarm"],row["harmed"],row["robust"]),(0,1,1))
        q[1].update(other_strict_delta=2)
        self.assertFalse(collapse(c,q)["robust"])
        q[1].update(lo=1.20)
        self.assertFalse(collapse(c,q)["harmed"])
        q[1].update(valid=0,error="after")
        self.assertNotIn("harmed",collapse(c,q))

    def test_public_gate(self):
        cells=values(40941)
        meta={"pr":40941}
        self.assertTrue(annotate(cells,meta,"dev")[0]["primary"])
        self.assertFalse(annotate(cells,meta,"public")[0]["every"])
        cells[17]["valid"]=0
        self.assertTrue(annotate(cells,meta,"dev")[0]["primary"])
        self.assertFalse(annotate(cells,meta,"public")[0]["complete"])
        cells[12]["valid"]=0
        self.assertFalse(annotate(cells,meta,"dev")[0]["primary"])
        self.assertTrue(labels((.4,1.3))["passed"])
        self.assertFalse(labels((.4,1.3))["guarded"])

    def test_matched(self):
        for pr,count in ((72225,11),(40941,13),(50362,24)):
            examples=list(matched(values(pr)))
            self.assertEqual(len(examples),count)
            self.assertTrue(all(e["before"]!=e["after"] for e in examples))

    def test_policy(self):
        cells=values(40941)
        points=sorted(cells[1:17],key=lambda x:x["minimum"])
        points[0].update(alarm=1)
        points[1].update(harmed=1,alarm=1,screened=1)
        meta,held=annotate(cells,dict(pr=40941,project="pd",kind="pair",op="topk"),"dev")
        results=list(policy_cases(meta,cells[0],held))
        q={t["policy"]:t for t in results if t["budget"]==2}
        small=q["minimum"]
        self.assertEqual((small["hit"],small["located"],small["joint"],small["seconds"]),(1,0,1,3))
        self.assertAlmostEqual(q["uniform"]["joint"],2/16)
        self.assertAlmostEqual(q["uniform"]["located"],.5*(1-comb(14,2)/comb(16,2)))
        obs=q["observed"]
        self.assertEqual(obs["seconds"],16+2*obs["cases"])
        self.assertEqual(obs["extra_s"],16-obs["cases"])
