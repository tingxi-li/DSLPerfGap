"""Check the fixed endpoints, guardrails and the direction of paired bounds."""
from collections import Counter
from itertools import product
import json
from unittest import TestCase

from .later_grid_check import BASES, FAMILY, K, draw
from .later_grid_plan import (FRAME, INPUT, corner, delta, encoded, exclusion, factors,
                              metric, plans, read, schedule, seed, spec)
from .later_grid_report import classify, face, fold, full, prior, table


class LaterPlan(TestCase):
    def test_all(self):
        pairs,rows,inputs=plans()
        self.assertEqual((len(pairs),len(rows),len(inputs)),(22,100,82))
        self.assertEqual(Counter(t["excluded"] for t in rows),{"":97,"gather_count":2,"tile_output":1})
        self.assertEqual(sum(x["original"] is None for x in inputs),43)
        self.assertEqual(len({p for (p,i),g in prior().items() if g}),5)
        self.assertEqual((FAMILY,K),(1968,5))
        self.assertNotIn(18930,FRAME)
        self.assertEqual({(v["pr"],v["loss"]) for v in pairs},set(prior()))
        keys={(int(t["pr"]),int(t["index"])):t for t in read(INPUT)}
        for d in pairs:
            p,l,g=d["pr"],d["loss"],d["gain"]
            self.assertTrue(l and g)
            self.assertEqual((keys[p,l]["loss"],keys[p,g]["gain"]),("1","1"))
            a,b=[json.loads(keys[p,i]["parameters"]) for i in (l,g)]
            cs=[json.loads(keys[p,j]["parameters"]) for j in range(1,17) if keys[p,j]["gain"]=="1"]
            self.assertEqual(metric(a,b,0)[:2], min(metric(a,c,0)[:2] for c in cs))
            axes=factors(p,a,b)
            self.assertEqual(a,corner(a,b,axes,0))
            self.assertEqual(b,corner(a,b,axes,2**len(axes)-1))
            self.assertFalse(any(exclusion(p,x) for x in (a,b)))
        for p in FRAME:
            cells=[x for x in inputs if x["pr"]==p]
            self.assertEqual(len(cells),len(set(t["parameters"] for t in cells)))
            for i,t in enumerate(cells):
                self.assertEqual(spec(t)["index"],i)
                if t["original"] is not None:
                    self.assertEqual(t["parameters"],keys[p,t["original"]]["parameters"])
            self.assertEqual(len({seed(p,j) for j in range(3)}|{seed(p,0,True)}),4)
            seeds=set()
            for j,s in [(0,True),(0,False),(1,False),(2,False)]:
                group=schedule(p,j,s)
                self.assertEqual(sorted(t["index"] for t in group),list(range(len(cells))))
                seeds.add(tuple(sorted({draw(p,j,spec(t),s) for t in group})))
            self.assertEqual({len(k) for k in seeds},{1})
            self.assertEqual(len(seeds),4)

    def test_constraints(self):
        a=dict(shape=[32,48],extra=[[32,48]],axis=0)
        b=dict(shape=[1024,1024],extra=[[512,1024]],axis=0)
        axes=factors(4989,a,b)
        self.assertEqual(len(axes),3)
        self.assertEqual(sum(j for _,j in axes),1)
        for m in range(8):
            v=corner(a,b,axes,m)
            self.assertEqual(v["shape"][1],v["extra"][0][1])
            self.assertEqual(exclusion(4989,v)!="",v["shape"][0]<v["extra"][0][0])
        self.assertFalse(exclusion(11053,dict(shape=[1,1,1024],scale=[[1,65536,1]])))
        self.assertTrue(exclusion(11053,dict(shape=[1,1,1025],scale=[[1,65536,1]])))
        self.assertEqual(delta({"a":[1]},{"a":[2,3]}),[("a",True)])

    def test_synthetic_paths(self):
        _,_,cells=plans()
        checks=[dict(pr=t["pr"],index=t["index"],run=r,valid=True) for t in cells for r in range(3)]
        times=[]
        for t,r,k,mode in product(cells,range(3),BASES,("graph","direct")):
            if t["frame"]=="I" and mode=="graph":
                continue
            x=1.4 if t["index"]%2==0 else .6
            times.append(dict(pr=t["pr"],index=t["index"],run=r,mode=mode,base=k,ratio=x,
                              lo=x,hi=x,low=x,high=x,aa=1.,delta=x-1,old_us=1.,new_us=x))
        out=full(cells,checks,times,prior())
        primary,=[v for v in table(out) if v["method"]=="ordinary" and v["pr"]=="all" and v["view"]=="primary"]
        self.assertEqual(primary["cells_unavailable"],0)
        self.assertEqual(primary["losses"],22)
        self.assertTrue(primary["flips"] and primary["face_valid"])
        checks[0]["valid"]=False
        bad=full(cells,checks,times,prior())
        self.assertEqual(sum(v["label"]=="invalid" for v in bad["cells"]),4)


class Estimates(TestCase):
    def test_marks(self):
        self.assertEqual(classify(1.2,1.21),"open")
        self.assertEqual(classify(.9,1/1.10),"within")
        self.assertEqual(classify(1.201,1.3),"loss")
        self.assertEqual(classify(.79,.88),"gain")

    def test_squares(self):
        def item(x):
            return {(r,b):(x,.99*x,1.01*x) for r,b in product(range(3),BASES)}
        z=face(item(1),item(2),item(3),item(6))
        self.assertEqual((z["valid"],z["interaction"],z["opposed"]),(1,0,0))
        u=face(item(1),item(2),item(2),item(1))
        self.assertEqual((u["interaction"],u["opposed"],u["interaction_sign"]),(1,1,-1))
        self.assertAlmostEqual(u["interaction_hi"],(1.01/1.98)**2)
        v=item(2)
        v[2,"aa"]=(1,.99,1.01)
        self.assertEqual(fold([v],[item(1)])["sign"],0)
        self.assertEqual(face(item(1),item(2),{},item(1))["valid"],0)
