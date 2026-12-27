"""Axes, eligibility of both endpoints and complete versus adjacent sets."""
from collections import Counter
import unittest

from .later_contexts import menu
from .model_pairs import RULES, format_args, geometry, index, lines, pair_info, summary


def node(t,g,condition="inside"):
    return dict(model=t["model"],url=t["pr"],pr=t["pr"],study=t["study"],
                detail=format_args(g),key=t["case"],panel="later",screen=1.,ratio=1.,
                delta=0,admitted="0",**{rule:condition for rule,_ in RULES})


class TestWorkloads(unittest.TestCase):
    def test_topology(self):
        v=[]
        for c in menu():
            t=dict(case=c.case,**{k:str(p) for k,p in vars(c).items()})
            g=geometry(t)
            v.append((node(t,g),g))
        nodes,edges=index(v)
        self.assertEqual(len(nodes),314)
        a=[t for t in edges if t["rule"]=="primary"]
        self.assertEqual(len(a),686)
        self.assertEqual(sum(t["adjacent"] for t in a),301)
        self.assertEqual(Counter(t["axis"] for t in a if t["pr"]=="107287"),{"batch":24})
        self.assertEqual({t["pr"] for t in a if t["cross_collection"]},{"122970","144679"})
        self.assertEqual(sum(t["mixed"]=="U2" for t in a),1)
        self.assertEqual(sum(t["gain_loss"] for t in a),0)
        self.assertEqual(sum(q["pairs"] for q in summary(a) if q["subset"]=="panel"),987)

    def test_hole(self):
        z=[]
        for i,flag in enumerate(("faster","invalid","slower")):
            g=dict(family="f",batch=str(i+1))
            z.append((node(dict(case=str(i),model="x",pr="101",study="f"),g,flag),g))
        _,edges=index(z)
        values=[q for q in summary(edges) if q["subset"]=="panel" and q["rule"]=="primary"]
        self.assertEqual([(q["sample"],q["eligible"],q["gain_loss"]) for q in values],
                         [("neighbor",0,0),("any",1,1)])

    def test_source(self):
        x=dict(primary="unresolved",screen=.88)
        y=dict(primary="slower",screen=1.01)
        a=pair_info(x,y,"primary")
        self.assertEqual((a["gain_loss"],a["screen_loss"],a["confirmed_screen_loss"]),(0,1,0))
        self.assertEqual(pair_info(y,dict(x,primary="faster"),"primary")["confirmed_screen_loss"],1)
        self.assertEqual(pair_info(y,dict(x,primary="bypass"),"primary")["screen_loss"],0)

    def test_prefill(self):
        params=dict(total="65",query="65",dtype="fp16")
        self.assertEqual({v[0] for v in lines(params)},{"prefill","total","query"})
        matched=set((a,key) for a,n,key in lines(params))
        def common(other):
            return {a for a,n,key in lines(other) if (a,key) in matched}
        self.assertEqual(common(dict(params,total="64",query="64")),{"prefill"})
        self.assertEqual(common(dict(params,total="66",query="2")),set())
        self.assertEqual(common(dict(params,total="66",dtype="bf16")),set())
        self.assertEqual(common(dict(params,query="1")),{"query"})
