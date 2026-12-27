"""Inference-length transformations and numerical accounting, no model bytes required."""
from collections import Counter
from itertools import product
from unittest import TestCase

from .stats import lower_rank
from .traffic_check import PARENTS, family, timing
from .traffic_design import (ARMS, FILES, MAX_N, MEASURES, MODELS, REPLICATES, STRATA, distributions,
                             draw, histogram, order, rank, verify)
from .traffic_report import (aggregate, agreed, collapse, local_point, summarize, whole)


def samples(phase, increment=4., duplicate=0.):
    n = 31 if phase=="local" else 11
    t = dict(kind="time",phase=phase,inner=1,prep=None,wall_s=1.,
             samples={a:[10.+x]*n for a,x in zip(ARMS,(0.,duplicate,increment,0.),strict=True)},
             order=[list(ARMS) for _ in range(n)])
    return t


def local(r,increment=4.,duplicate=0.):
    return dict(valid=1,repair=1,run=r,**timing(samples("local",increment,duplicate),"local"))


class TrafficTest(TestCase):
    def test_hist(self):
        z = histogram([(3,2),(2,4),(3,3)])
        self.assertEqual(z,{3:dict(first=1,step=1,flat=1),4:dict(first=2,step=3,flat=1),
                            5:dict(first=0,step=2,flat=1)})
        self.assertRaises(AssertionError,histogram,[(4,1)])
        self.assertRaises(AssertionError,histogram,[(0,5)])

    def test_census(self):
        self.assertEqual(len(verify()),7919)
        for i,(k,z) in enumerate(distributions().items()):
            self.assertEqual(len(z),(7720,7077)[i])
            self.assertEqual(sum(x["step"] for x in z.values()),FILES[k][1])
            self.assertEqual(sum(x["first"] for x in z.values()),FILES[k][0])
        self.assertEqual((min(verify()),max(verify())),(3,MAX_N))

    def test_rank_is_uniform(self):
        for t in (1,2,7,15,16,17,410):
            counts = Counter(rank(t,j,u) for j in range(STRATA) for u in range(t))
            self.assertEqual(counts,dict.fromkeys(range(t),STRATA))

    def test_draws(self):
        targets = distributions()
        for r in range(3):
            samples = list(draw(r))
            seq = order("q3",r,"full")
            self.assertEqual(len(samples),1248)
            self.assertNotEqual(seq,samples)
            self.assertNotEqual(seq,order("qwen",r,"full"))
            self.assertCountEqual([tuple(x.values()) for x in samples],[tuple(x.values()) for x in seq])
            self.assertTrue(all(targets[q["trace"]][q["n"]][q["measure"]]>0 for q in seq))
            self.assertEqual({v["n"] for v in order("qwen",r,"local")},set(verify()))

    def test_events(self):
        q = samples("full")
        self.assertEqual(timing(q,"full")["old_new_pct"],40)
        q["order"][0][0]="new"
        self.assertRaises(AssertionError,timing,q,"full")
        bad = samples("local")
        bad["samples"]["new"][7] = float("inf")
        self.assertRaises(AssertionError,timing,bad,"local")
        self.assertEqual(lower_rank(31,family()),3)

    def test_confirmation(self):
        z = [local(r) for r in range(3)]
        self.assertEqual(local_point(z)["joint_plus2"],1)
        self.assertEqual(local_point([local(0,-3.),*z[1:]])["loss"],1)
        self.assertEqual(local_point([*z[:2],local(2,1.)])["loss"],0)
        self.assertEqual(local_point([local(0),local(1,4.,.1),dict(z[2],valid=0)])["usable"],0)
        self.assertEqual(local_point([local(0),local(1,4.,2.1),local(2)])["stable"],0)
        self.assertEqual(local_point([local(r,-3.) for r in range(3)])["gain"],1)
        self.assertEqual(local_point([local(r,2.) for r in range(3)])["loss"],0)

    def test_weighting(self):
        q = [dict(old_us=10,old_new_pct=50,old_new_delta=5),dict(old_us=100,old_new_pct=-20,old_new_delta=-20)]
        row = aggregate([(0,2),(1,1)],q,"old","new")
        self.assertAlmostEqual(row["pct"],-1000/120)
        self.assertAlmostEqual(row["mean_pct"],80/3)
        self.assertGreater(row["mean_pct"]* -row["pct"],0)

    def test_full(self):
        seq = list(verify())
        # Only the exact lengths sampled by the whole-model panel are needed here.
        local_table = []
        models = []
        exact = []
        vals = dict(valid=1,repair=1,**timing(samples("full"),"full"))
        for m in MODELS:
            local_table.extend(dict(model=m,n=n,run=0,**vals) for n in seq)
            models.extend(dict(model=m,**x,**vals) for r in range(3) for x in draw(r))
            for s,w,b,a in product(FILES,MEASURES,PARENTS,("new","restore")):
                exact.append(dict(model=m,trace=s,measure=w,base=b,arm=a,run=0,
                                  total=12,valid=12,delta=4 if a=="new" else 0.))
        z,r,e = whole(models,local_table,exact)
        self.assertEqual((len(z),len(r),len(e)),(40*6*REPLICATES,240,40))
        for x in e:
            if "total" in x and x["arm"]=="new":
                self.assertEqual(x["classification"],"loss")
                self.assertEqual(x["above"],x["total"])
                self.assertEqual(x["hist_pct"],x["sample_pct"])
            else:
                self.assertEqual(x["classification"],"bounded")
        self.assertRaises(AssertionError,whole,models[:-1],local_table,exact)

    def test_intervals(self):
        q = [dict(rep=i,valid=1,pct=i,duplicate=0.) for i in range(REPLICATES)]
        z = summarize(q)
        self.assertEqual((z["lo"],z["hi"]),(2,10))
        cases = [dict(z,run=r,base=b) for r,b in product(range(3),PARENTS)]
        self.assertEqual(collapse(cases)["classification"],"loss")
        cases[-1]["stable"] = 0
        self.assertEqual(collapse(cases)["classification"],"unstable")
        self.assertEqual(agreed(.5,1.,True,True),"bounded")
        self.assertEqual(agreed(-2,-1.,True,True),"unresolved")
