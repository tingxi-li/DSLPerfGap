"""CPU tests of routing, exclusions and confidence rules in RMSNorm consumers."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase
from .rms_model_plan import ARMS,MODELS,PHASES,expected,gate,names,plan
from .rms_model_report import block,decision,effects,logit,summarize
from .rms_model_suite import trace,signature


def sample(phase,**values):
    return dict(samples={"norm_"+a:[float(values.get(a,100))]*31 for a in names(phase)})


def evidence(t,bad=None):
    q=dict(finite=True,rel=0.,peak=0.,top1=True,equal=True,strict=True)
    rows=[]
    for r in range(4):
        for a in ARMS:
            old=q if (a,r)!=bad else dict(q,top1=False,rel=.004,peak=.03,strict=False,equal=False)
            rows.append(logit(t,r,a,dict(old=old,stock=q)))
    return rows


def example(t,phase,key="all",**values):
    return [next(x for x in block(t,r,phase,sample(phase,new=81,**values)) if x["contrast"]==key)
            for r in range(3)]


class NormRules(TestCase):
    def setUp(self):
        self.t=next(x for x in plan("tiny",3) if x["rows"]==64 and x["batch"]==1)

    def test_design(self):
        for k,count in MODELS.items():
            record=None
            for r in range(4):
                a=sorted(plan(k,r),key=lambda v:v["index"])
                self.assertEqual([t["rows"] for t in a],[63,64,65,512,1024,1,2,16])
                self.assertEqual(Counter(t["context"] for t in a),dict(decode=3,prefill=5))
                self.assertEqual([t["native"] for t in a],["v8","v8","v4","v4","v4","v8","v8","v8"])
                self.assertEqual([t["sites"] for t in a],[count]*8)
                if record:
                    self.assertEqual(record,a)
                record=a

    def test_routing(self):
        for k,n in MODELS.items():
            for t in plan(k,0):
                for p in ("model","sequence"):
                    self.assertEqual(expected(t,"first",p),Counter({"old":n-1,t["native"]:1}))
                    self.assertEqual(expected(t,"first1",p),Counter(old=n-1,split=1))
                    self.assertEqual(expected(t,"new1",p),expected(t,"split",p))
                    self.assertEqual(expected(t,"four",p),Counter(v4=n))
                    self.assertEqual(expected(t,"aa1",p),Counter(old=n))
                self.assertEqual(expected(t,"new","one"),Counter({t["native"]:1}))

    def test_malformed_trace(self):
        e=dict(kernel="vectorized_rms_norm_kernel_fLi8E",status=0,kind=0,grid=[64,1,1],block=[256,1,1],shared=0)
        v=dict(hist={"v8":1},kernels=[e],rms=signature([e],True),count=1,rest=0)
        trace(self.t,"new","one",v)
        for a in ("old","new1","four"):
            with self.assertRaises(AssertionError):
                trace(self.t,a,"one",v)
        w=deepcopy(v)
        w["kernels"][0]["grid"][0]+=1
        with self.assertRaises(AssertionError):
            trace(self.t,"new","one",w)

    def test_thresholds(self):
        q=dict(rel=.005,top1=True,finite=True)
        self.assertTrue(gate(q))
        for change in (dict(rel=.005001),dict(top1=False),dict(finite=False)):
            self.assertFalse(gate(q|change))
        for p,x in (("model",.99),("model",1.01),("sequence",1.20),("one",10/11)):
            self.assertEqual(decision(x,x,p,True,True),"open")
        self.assertEqual(decision(.93,1.08,"one",True,True),"inside")
        self.assertEqual(decision(1.02,1.08,"model",True,True),"loss")
        self.assertEqual(decision(1.19,1.24,"sequence",True,True),"open")
        self.assertEqual(decision(.2,.3,"one",True,False),"unstable")
        self.assertEqual(decision(.2,.3,"model",False,False),"invalid")

    def test_negative_control(self):
        for v in (99,101):
            self.assertFalse(example(self.t,"model",aa=v)[1]["stable"])
        self.assertTrue(example(self.t,"model",aa=100.999999)[1]["stable"])
        for x,y,z in ((100,105,1),(100,106,0),(1,2.999999,1),(1,3,0),(105,100,1)):
            self.assertEqual(example(self.t,"one",aa=y,old=x)[1]["stable"],z)

    def test_failed_preflight_comparison(self):
        for p in PHASES:
            cells=example(self.t,p)
            for a in ("new","aa","old"):
                out=effects(self.t,p,"all",evidence(self.t,(a,3)),cells)
                self.assertFalse(out["pre_logit"])
                self.assertEqual(out["label"],"invalid" if p=="model" else "gain")
                self.assertEqual(out["ratio"],"" if p=="model" else .81)
            out=effects(self.t,p,"all",evidence(self.t,("new1",1)),cells)
            self.assertEqual(out["joint_label"],"gain")

    def test_late_confirmation(self):
        p="model"
        cells=example(self.t,p)
        rows=evidence(self.t)
        cells[0]["stable"]=0
        self.assertEqual(effects(self.t,p,"all",rows,cells)["label"],"gain")
        cells[2]["copy_high"]=.9999
        out=effects(self.t,p,"all",rows,cells)
        self.assertEqual((out["label"],out["joint_label"]),("gain","open"))
        cells[2]["stable"]=0
        self.assertEqual(effects(self.t,p,"all",rows,cells)["joint_label"],"unstable")

    def test_count_settings(self):
        cases=[]
        for k in MODELS:
            for t in plan(k,0):
                invalid=("new",0) if t["rows"]==64 else None
                cases.append(effects(t,"model","all",evidence(t,invalid),example(t,"model")))
        all_rows,*groups=list(summarize(cases))
        self.assertEqual((all_rows["valid"],all_rows["gain"],all_rows["invalid"]),(14,14,2))
        self.assertEqual(all_rows["calls_v8"],(45+49)*5)
        self.assertEqual([x["invalid"] for x in groups],[1,1])
