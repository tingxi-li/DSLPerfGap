from itertools import combinations,product
from random import Random
from unittest import TestCase

from .bias_design import indices as earlier
from .stats import pair
from .vtrace_budget import random_success
from .vtrace_design import CHANGES,TYPES,check,indices,models,priorities,sequence,settings
from .vtrace_report import pair31,paired,verdict,KEY,repeated


class VisionTests(TestCase):
    def test_frame(self):
        check()
        n=real=synthetic=0
        for k in models():
            for dt,b in settings(k,0):
                n+=1
                for t,prs in sequence(k,0,dt,b):
                    real+=len(prs)
                    if t["example"]:
                        synthetic+=len(prs)
        self.assertEqual((n,real,synthetic),(68,13232,2496))
        old={n for r in range(4) for q in earlier(r) for n in q}
        new={n for r in range(4) for n in indices(r)}
        self.assertFalse(old & new)

    def test_captured_design(self):
        for op,prs in CHANGES.items():
            for pr,dt in product(prs,TYPES):
                d=priorities(pr,dt)
                self.assertEqual(len(d["first"]),40 if op=="layer" else 33)
                self.assertEqual(d["extremes"][:2],[d["minimum"][0],d["maximum"][0]])

    def test_fixed_ranks(self):
        rng=Random(472)
        for n in range(8):
            x=[rng.random()+1 for _ in range(31)]
            y=[rng.random()+1 for _ in range(31)]
            a,b=pair(x,y),pair31(x,y)
            self.assertEqual(a,{k:b[k] for k in a})

    def test_validity(self):
        header=dict.fromkeys(KEY,0)
        series=[]
        q=[]
        for r in range(3):
            v=dict(**header,run=r,status="ready",old_launch="k0",new_launch="k1",old_path="l",
                   new_path="l",old_conventional=True,new_conventional=False,old_distribution=None,
                   new_distribution=None)
            q.append(v)
            samples=dict(old=[15]*31,aa=[15]*31,new=[12 if r==0 else 20]*31)
            series.extend(paired(v,dict(cold=samples)))
        result=verdict(q,series,"cold")
        self.assertEqual((result["label"],result["joint"],result["same_path"],result["same_launch"]),
                         ("loss",0,1,0))
        q[0]["status"]="numeric"
        self.assertEqual(verdict(q,series[1:],"cold")["label"],"invalid")

    def test_repeated_width_and_count(self):
        same=dict(pr=1,op="layer",model="m",phase="cold",dtype="f16",first=1,m=7,n=384,
                  gate=1,input="real",batch=1,frequency=2,valid=1,stable=1,alarm=0,joint=0,
                  loss2=0,strict2=0,used=0,same_launch=1,label="gain",strict="other",ratio=.8)
        rows=[dict(same,site=i,example=int(i==1)) for i in (2,1)]
        result,=repeated(rows)
        self.assertEqual((result["width"],result["n"],result["lead"]),(384,2,"gain"))

    def test_uniform(self):
        for n in range(1,8):
            for h,k in product(range(n+1),repeat=2):
                brute=[any(v<h for v in a) for a in combinations(range(n),k)]
                self.assertAlmostEqual(random_success(n,h,k),sum(brute)/len(brute))
