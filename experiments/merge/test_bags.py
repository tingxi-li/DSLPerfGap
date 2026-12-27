"""Offline regression guards for the bounds-check study."""
from collections import Counter
from fractions import Fraction as Q
from unittest import TestCase

import numpy as np

from .bags_design import PHASES,arms,blocks,branch,crossover,dispatch,geometry,lengths,plan,verify
from .bags_graphs import describe
from .bags_report import SINGLE,DIRECT,combine,compare,estimate,stable,summarize
from .bags_suite import negative,setup


def data(baseline,alt,aa=None):
    values=dict(old=baseline,aa=baseline if aa is None else aa,new=alt,off=baseline,thread=alt)
    return {a:[round(x*10**6)]*31 for a,x in values.items()}


def decision(baseline,alt,aa=None,s="write"):
    cache={(0,s,r):data(baseline,alt,aa) for r in range(3)}
    return next(estimate(cache,SINGLE,0,s))


class BagsTest(TestCase):
    def test_plan(self):
        grid,edges=verify()
        self.assertEqual(len(grid),438)
        self.assertEqual(len(plan()[0]),126)
        for e in edges:
            t,u=grid[e["source"]],grid[e["target"]]
            if e["category"]=="unused":
                self.assertEqual(t["boundary"] in (2,3,4),bool(e["switch"]))
                self.assertEqual(t["avg"],u["avg"])
                self.assertEqual((t["aligned"],u["aligned"]),(1,0))
                self.assertEqual(t["threshold"],2*u["threshold"])
                self.assertEqual(t["used"],u["used"])
            if e["category"] in ("histogram","random","mirror"):
                a,b=lengths(t,3),lengths(u,3)
                self.assertTrue(np.array_equal(np.sort(a.reshape(-1,1024)),np.sort(b.reshape(-1,1024))))
                self.assertFalse(np.array_equal(a,b))
                v,w=describe(a),describe(b)
                self.assertEqual(v["histogram"],w["histogram"])
                if e["category"]=="histogram":
                    self.assertEqual(v["maxima"],w["maxima"]*e["spacing"])
                if e["category"]=="mirror":
                    self.assertEqual(v["maxima"],w["maxima"])
        self.assertEqual(sum(q["switch"] for q in edges),39)
        self.assertEqual(sum(2+2*q["module"] for q in edges),600)

    def test_boundary(self):
        bs=crossover(64,8)
        self.assertEqual(bs,(16383,16384,16385,32767,32768,32769))
        self.assertEqual([dispatch(b,b*8,64)["new"] for b in bs],["warp"]*4+["thread"]*2)
        self.assertEqual([dispatch(b,b*8+1,64)["new"] for b in bs],["warp"]+["thread"]*5)
        self.assertEqual(dispatch(131072,131072*73,64)["new"],"warp")

    def test_blocks(self):
        g=next(g for g in plan()[0] if len(g)>10)
        for s in PHASES:
            p,k=g[0]["pr"],g[0]["group"]
            schedule=blocks(p,1,k,g,s)
            self.assertEqual(len(schedule),31)
            self.assertNotEqual(schedule,blocks(p,2,k,g,s))
            labels=[f'{t["index"]}:{a}' for t in g if t["module"] or s in PHASES[:2] for a in arms(s)]
            self.assertTrue(all(Counter(row)==Counter(labels) for row in schedule))

    def test_graph_control(self):
        g=next(g for g in plan()[0] if g[0]["boundary"]==3 and len(g)==2)
        graphs=[]
        for q in g:
            for a in arms("write"):
                grid,block=geometry(q,a)
                tag="v2" if branch(q,a)=="warp" else "thread_per_bag"
                n="bounds_check_indices_kernel_"+tag+"IlLb0ELN10fbgemm_gpu15BoundsCheckModeE7EEv"
                kernel=dict(kind=0,kernel=n,status=0,block=block,grid=grid,shared=0)
                graphs.append(dict(padding=q["padding"],scope="op",arm=a,nodes=[kernel,dict(kind=2)]))
        event=dict(kind="setup",graphs=graphs)
        links=setup(event,g,108)
        self.assertEqual(len(links),10)
        m=g[0]["used"]
        probes=[dict(key=[64,a,z,("thread" if z else "warp") if a=="new" else ""],
                     indices=[0,m//2,m-1],repaired=True,count=3) for _,z,a in links]
        x=dict(kind="negative",probes=probes)
        self.assertTrue(negative(x,g,links,set()))
        x["probes"][2]["count"]=4
        self.assertFalse(negative(x,g,links,set()))
        graphs[-1]["nodes"][0]["grid"][0]+=1
        with self.assertRaises(AssertionError):
            setup(event,g,108)

    def test_crossings(self):
        for baseline,alt,name in [(10,12,"open"),(10,11,"open"),(11,10,"open"),(11,9,"gain"),
                                  (10,10,"inside"),(10,13,"loss")]:
            self.assertEqual(decision(baseline,alt)["label"],name)
        self.assertEqual(decision(10,13)["plus2"],1)
        self.assertEqual(decision(3,5)["plus2"],0)
        self.assertEqual(decision(10,13,12)["label"],"unstable")
        self.assertEqual(decision(2,3,3.2)["label"],"open")
        self.assertEqual(decision(100,101,s="module8")["label"],"open")
        self.assertEqual(decision(100,102,s="module8")["label"],"loss")
        self.assertFalse(stable(data(100,110,99),"module8"))
        self.assertFalse(stable(data(100,110,101),"module8"))
        # A/A is within the drift margin but the second baseline precludes a loss.
        self.assertEqual(decision(100,122,104)["label"],"open")

    def test_pairing(self):
        x=[10]*31
        y=[20]*31
        z=[5]*31
        w=[5]*31
        v=compare(x,y,z,w)
        self.assertEqual(v["ratio"],Q(1,2))
        self.assertEqual(v["gap"],Q(-10,1000000))
        q=compare([1]*31,[1]*7+[3]*24)
        d=summarize([[q]]*3,[False,True,True],"repeat")
        self.assertEqual((d["label"],d["joint_label"]),("loss","open"))
        cache={(i,"write",r):data(100,50 if i==0 else 140) for r in range(3) for i in (0,1)}
        def view(tests):
            return {t["test"]:t for t in estimate(cache,tests,0,"write",1)}
        d=combine(dict(source=0,target=1),"write",decision(100,50),decision(100,140),view(DIRECT),view(SINGLE))
        self.assertTrue(d["gain_loss"] and d["direct_loss"] and d["interaction_loss"])
        self.assertEqual(d["interaction_ratio"],Q(14,5))
        self.assertFalse(d["fixed"] or d["resolved"])
