"""Schedule controls and endpoint accounting. Uses artificial times, no GPU."""
import unittest
from collections import Counter

from .predecessor_design import (BLOCKS,BODY,COUNT,DESIGNS,PREV,TARGETS,conditions,ident,schedule,workload)
from .predecessor_check import timer
from .predecessor_report import ID,REGIMES,counts,merge,movement,screen,summary
from .predecessor_stats import collect,combine,intervened,precursors,runs,targets


def example(k=0,missing=False):
    q=dict(pr=3465,index=k)
    _,_,plan=schedule("lm",q,1)
    out={}
    for ph,rows in plan.items():
        raw=dict(kind="time",order=rows,phase=ph,wall_s=.02,samples={})
        for p,label in rows[0]:
            old=BODY[label]=="old"
            time=(20 if p=="old" else 30) if old else 25
            if k==0:
                time=20 if old else 10
            raw["samples"][ident(p,label)]=[time]*BLOCKS
        timer(raw,ph,rows)
        out[ph]=raw
    out["original"]=dict(out["two_old"],order=[[x[1] for x in row] for row in plan["two_old"]])
    if missing:
        out.pop("assigned")
    return out


class TestPredecessor(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(sum(len(workload(study)) for study in DESIGNS),391)
        self.assertEqual(len({ident(p,k) for p,k in conditions()}),14)
        draw=dict(pr=3465,index=1)
        for r in range(3):
            cap,order,plan=schedule("lm",draw,r)
            self.assertEqual(set(cap),set(BODY))
            self.assertEqual(set(order),set(COUNT))
            for old,new in zip(plan["two_old"],plan["two_new"],strict=True):
                self.assertEqual([BODY[k]=="old" for p,k in old],[BODY[k]=="new" for p,k in new])
            for row in plan["assigned"]:
                self.assertEqual(len(row),8)
                self.assertEqual({(p,k) for p,k in row},{(p,k) for p in PREV for k in TARGETS})
                self.assertNotEqual(row[0][0],row[4][0])
        self.assertNotEqual(schedule("lm",draw,0),schedule("lm",draw,1))

    def test_strata(self):
        obs=example(1)
        self.assertEqual(list(precursors(obs["original"])),list(precursors(obs["two_old"])))
        freq=Counter()
        for t in precursors(obs["original"]):
            freq[t["target"]]+=t["n"]
        self.assertEqual(sum(freq.values()),3*BLOCKS-1)
        self.assertIn(freq["old"],[2*BLOCKS-1,2*BLOCKS])
        raw=obs["assigned"]
        self.assertTrue(all(targets(raw,"balanced")["old"]==25))
        self.assertTrue(all(targets(raw,"opposite")["old"]==30))
        self.assertTrue(all(targets(raw,"self")["old"]==20))
        raw["samples"]["old_aa"].pop()
        with self.assertRaises(AssertionError):
            timer(raw,"assigned",raw["order"])

    def test_decisions(self):
        arms=[]
        rows=[]
        for r in range(3):
            for i in range(17):
                key=dict(study="lm",pr=3465,index=i,run=r,op="prefill",dev=int(i==0),ip=0)
                obs=example(i,missing=(i==16 and r==1))
                rows.extend(runs(key,obs))
                arms.extend(intervened(key,obs))
        cells=list(merge(rows,(*ID,"phase"),collect,"pair"))
        effects=list(merge(arms,(*ID,"side","target"),collect,"target"))
        sides=list(merge(effects,(*ID,"side"),combine))
        shifts=list(movement(cells))
        self.assertEqual(sum(1-s["valid"] for s in sides),2)
        self.assertEqual(sum(s.get("material",0) for s in sides),15)
        reversal=next(z for z in shifts if z["index"]==5 and z["start"]=="self")
        self.assertEqual((reversal["reversal"],reversal["direction"],reversal["material"]),(1,-1,1))
        self.assertEqual(sum(x.get("reversal",0) for x in shifts),15)
        self.assertEqual(len(list(counts(sides,shifts))),24)
        panels=list(screen(cells))
        self.assertEqual(len(panels),len(REGIMES))
        data={x["phase"]:x for x in summary(panels) if x["gate"]=="fixed" and x["subset"]=="all"}
        self.assertEqual(data["original"]["selected"],1)
        self.assertEqual(data["balanced"]["matched"],0)
        self.assertEqual(data["pair"]["harmed"],0)

    def test_disagreement(self):
        v=dict(side="old",valid=1,old_us=10.,new_us=13.,ratio=1.30,delta=3,sim_lo=1.21,
               sim_hi=1.42,sim_delta_lo=2.1,sim_delta_hi=4,direction=1,material=1)
        a=dict(v,target="aa")
        b=dict(v,target="old",sim_lo=.99,direction=0,material=0)
        self.assertEqual(combine([a,b])["direction"],0)
        c=dict(v,target="old",sim_delta_lo=1.,material=0)
        self.assertEqual((combine([a,c])["direction"],combine([a,c])["material"]),(1,0))
