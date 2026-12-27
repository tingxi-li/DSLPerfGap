import unittest

from .guard_check import numeric
from .guard_design import MODELS,grid,ids,inputs,sites,use
from .guard_report import direction


class Guard(unittest.TestCase):
    def test_schedules(self):
        self.assertEqual(sum(len(inputs(k,r)) for r in range(3) for k in MODELS),420)
        self.assertEqual(len({v for r in range(3) for j in range(7) for v in ids(r,8,j)}),168)
        for k in MODELS:
            for q in grid(k):
                t=sites(q)
                n=15 if k=="unet" else 5
                self.assertEqual(sum(r["focus"] for r in t),n)
                self.assertEqual(sum(r["control"] for r in t),n)
                self.assertTrue(all(use(r,"reset")==("new",512) for r in t))
                self.assertTrue(all(not(r["focus"] and r["control"]) for r in t))
                expected=15 if k=="unet" else (5 if q["width"] in (191,192) else 0)
                self.assertEqual(sum(use(r,"new")[1]==32 for r in t),expected)
                forced=22 if k=="unet" else 5 if q["stress"] else 0
                self.assertEqual(sum(use(r,"pin")[1]==32 for r in t),forced)

    def test_direction(self):
        r=dict(relative=True,valid=False,stable=True,lower=1.014,upper=1.018)
        self.assertEqual(direction(r),"invalid")
        self.assertEqual(direction(r,rel=True),"slower")
        self.assertEqual(direction(r,2,True),"inside")
        r.update(valid=True,stable=False)
        self.assertEqual(direction(r),"unstable")
        r.update(stable=True,lower=1.01)
        self.assertEqual(direction(r),"unresolved")

    def test_validity(self):
        t=dict(finite=True,strict=False,rel_l2=2e-6,exact=False,max_abs=.001,matches=8,n=8)
        self.assertEqual(numeric(t),(0,1))
        t.update(strict=True,matches=7)
        self.assertEqual(numeric(t),(0,0))


class GuardPolicy(unittest.TestCase):
    def test_priorities(self):
        from .guard_policy import guards
        nodes=[dict(size=s,count=c,width=w) for s,c,w in ((14,3,512),(1,2,480),(30,1,2048),(10,2,320))]
        self.assertEqual(guards(nodes),[3,0,2,1])
        self.assertEqual(guards([nodes[0],nodes[2]]),[0,1])

    def test_collapse(self):
        from .guard_policy import collapse
        q=grid("resnet")[0]
        t=sites(q)
        v=[dict(site=r["site"],visits=1,stride="plain",slot=r["site"],span=r["span"]) for r in t]
        groups=collapse(q,v)
        self.assertEqual(len(groups),12)
        self.assertEqual(sum(r["count"] for r in groups),53)

    def test_macro(self):
        from .guard_policy import METRICS,summarize
        examples=[]
        for m,e in (("A",1),("A",3),("B",6)):
            examples.append(dict(pr=46170,regime="stress",prep="evict",budget=1,strategy="guard",
                                 model=m,eligible=1,local_ok=1,**dict.fromkeys(METRICS,e)))
        row,=summarize(examples)
        self.assertEqual(row["error_pp"],4)
        self.assertEqual(row["error_pp_models"],2)
        self.assertEqual(row["error_pp_n"],3)
