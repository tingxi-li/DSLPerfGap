from itertools import product
from unittest import TestCase

from .shift_design import (ARMS,CHANGES,DEPLOY,FULL,MODELS,PHASES,TYPES,WIDE,assignments,
                           images,levels,menu,sites)
from .shift_report import FACTORS,K,compare,contrasts,diff,extract,summarize,counts,represent,strategy
from .shift_full_report import observations,runs,effects,predict,summary
from .check_consumers import between,rank
from .bias_design import indices as prior_bias
from .vtrace_design import indices


def synthetic(i,delays):
    row=sites("g06n")[i]
    q=dict(row,pr=30217,dtype="f16",image="x")
    ps=levels(row,30217)
    marks={p:dict(below=0,zeros=0,gold="gold") for p in ps}
    valid={p:dict(valid=True,hashes={a:"same" for a in ARMS},
                  quality={a:dict(checks=dict(y=dict(mass=0,relative=0,distribution=True))) for a in ARMS})
           for p in ps}
    times={s:{p:{a:[float(delays.get((a,p),1))]*31 for a in ARMS} for p in ps} for s in PHASES}
    data,paired,checks=[],[],[]
    for r in range(3):
        extract(dict(q,run=r),valid,times,marks,data,paired,checks)
    cells=list(summarize(data))
    return cells,list(contrasts(paired,cells))


class Shift(TestCase):
    def test_frozen(self):
        self.assertEqual([s["site"] for s in sites()],[t["site"] for m in MODELS for t in menu(m)])
        self.assertEqual(len(sites()),144)
        self.assertEqual(sum(s["role"]=="shift" for s in sites()),49)
        seen=set()
        for r in range(4):
            for scope in (False,True):
                ids=set(images(r,scope))
                self.assertFalse(seen&ids)
                seen.update(ids)
        for r in range(4):
            self.assertFalse(seen.intersection(indices(r)))
            self.assertFalse(any(seen.intersection(z) for z in prior_bias(r)))
        self.assertEqual(sum(len(levels(s,p))*2 for s in sites() for p in CHANGES),3596)
        self.assertEqual(K,rank(31,FACTORS))

    def test_design(self):
        for s in sites():
            if s["partner"]>=0:
                z,=[t for t in sites(s["model"]) if t["site"]==s["partner"]]
                self.assertEqual(z["partner"],s["site"])
                self.assertEqual((z["m"],z["n"],z["excluded"]),(s["m"],s["n"],s["excluded"]))
            self.assertNotEqual(assignments(s,"shift"),assignments(s,"plain"))
        self.assertEqual([t["site"] for t in sites() if levels(t,FULL[0])==WIDE],[454])

    def test_paired(self):
        base={k:[2+j%4 for j in range(31)] for k in ARMS}
        changed=dict(base,new=[1.5*v for v in base["new"]])
        for what,ref,m in compare(changed,base):
            self.assertAlmostEqual(m["lower"],1. if what=="old" else 1.5)
            check=between(dict.fromkeys(range(3),changed),dict.fromkeys(range(3),base),what)
            self.assertEqual(m["upper"],check["upper"])
        self.assertEqual(diff(True,True,1.10,1.3),"unresolved")
        self.assertEqual(diff(True,True,1.,1.),"bounded")

    def test_fixed(self):
        cells,changes=synthetic(5,{("new",100):1.5})
        self.assertEqual(len(cells),2*len(WIDE))
        self.assertEqual(sum(q["label"]=="loss" for q in cells),2)
        self.assertEqual(len(changes),18)
        self.assertEqual(sum(q["strict"]=="larger" for q in changes),12)
        self.assertTrue(all(v["exact"] for v in changes))
        rows=[dict(q,dtype=dt,site=x) for q in changes for dt in TYPES for x in range(49)]
        self.assertEqual(len(list(counts(rows))),54)

    def test_invalid_screen_keeps_slot(self):
        s=sites()[0]
        point=dict(s,pr=31821,dtype="f16",phase="cold",actual=1,stable=1,
                   joint=0,alarm=0,label="invalid")
        other=dict(point,site=999,label="other")
        for row in represent([point,other]):
            self.assertEqual(row["unknown"],1)
        for row in represent([point,dict(other,label="loss",alarm=1,joint=1)]):
            self.assertEqual(row["unknown"],0)
            self.assertEqual(row["positive"],1)
            if row["strategy"]=="first":
                self.assertEqual(row["located"],0)
            elif row["strategy"]=="uniform":
                self.assertEqual(row["located"],.5)

    def test_shape(self):
        test=[]
        for s,p,dt,mode in product(sites(),CHANGES,TYPES,PHASES):
            hit=int(s["role"]=="shift")
            test.append(dict(s,pr=p,dtype=dt,phase=mode,actual=1,stable=1,
                             joint=hit,alarm=hit,label="loss" if hit else "other"))
        r=list(strategy(list(represent(test))))
        self.assertEqual(len(r),50)
        for t in r:
            if t["strategy"]=="first":
                self.assertEqual(t["located"],0.)
            if t["strategy"] in ("second","last","masked"):
                self.assertEqual(t["located"],t["positive"])

    def test_model(self):
        q=[]
        rows=[]
        parent={a:dict(exact=True,finite=True,top=True,rel_l2=0) for a in DEPLOY}
        ctrl={a:dict(passed=True,probability=True) for a in DEPLOY}
        image=dict(image="a",same=parent)
        checks={mag:dict(parent=parent,reference=parent,calls=ctrl) for mag in (100,64)}
        data={mag:{a:[1.04 if mag==100 and a in ("shift","new") else 1.]*21 for a in DEPLOY}
              for mag in checks}
        for m,p,r,j in product(MODELS,FULL,range(3),range(9)):
            observations(dict(model=m,run=r,pr=p,request=j),image,checks,data,q,rows)
        self.assertEqual((len(rows),len(q)),(8640,4320))
        agg=list(effects(list(runs(rows))))
        self.assertEqual(len(agg),144)
        for t in agg:
            expected="loss" if t["arm"]!="plain" and t["penalty"]!=64 else "bounded"
            self.assertEqual(t["label"],expected)
        inventory=[dict(pr=p,site=s["site"],penalty=j,dtype="f16",delta0=".001",phase=mode)
                   for p,s,mode in product(FULL,sites(),PHASES) for j in levels(s,p)]
        estimates=list(predict(agg,inventory))
        self.assertEqual(len(estimates),576)
        self.assertEqual(len(list(summary(estimates))),72)
