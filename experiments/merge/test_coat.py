"""Offline checks for packing, coverage, decisions and the paired layout interaction."""
from unittest import TestCase

from .coat_design import ALL,BATCHES,FULL,LAYOUTS,MODELS,assign,block,check,entry,groups,sites,spec
from .coat_report import (ENDPOINTS,K,block as measure,calls,effects,label,
                          primary_ok,reduce_batches)


class Packing(TestCase):
    def test_models(self):
        self.assertEqual(check(),86)
        self.assertEqual([len(sites(k)) for k in MODELS],[8,8,16,27,27])
        self.assertEqual(len({entry(k)["sha256"] for k in ALL}),8)
        self.assertEqual(sum(len(sites(k)) for k in ALL),164)
        self.assertEqual(groups(8,3137,19),[])
        self.assertEqual(groups(8,50,40),[4,8])
        self.assertEqual(block(50,320),(32,32))
        self.assertEqual(block(3137,8),(8,128))

    def test_order(self):
        for key in MODELS:
            for q in sites(key):
                for b in BATCHES:
                    for mode in LAYOUTS:
                        cfg=spec(q,b,"f16",mode)
                        g=cfg["g"]
                        self.assertEqual(cfg["n"],q["n"])
                        self.assertEqual(cfg["m"]*cfg["inner"],8*b*q["d"])
                        # Each output vector has exactly the same channel identities.
                        h=q["d"]
                        live={(row//(8//g),(row%(8//g))*g+col//h,col%h)
                              for row in range(cfg["m"]) for col in range(cfg["inner"])}
                        self.assertEqual(live,{(a,j,k) for a in range(b) for j in range(8) for k in range(h)})
                        self.assertEqual(cfg["inner"]%cfg["bx"],0)
                        self.assertEqual(cfg["inner"]%4,0)
                self.assertEqual({assign("first",q["site"]),assign("rest",q["site"])},{"old","new"})

    def test_numeric(self):
        old=dict(finite=True,rel_l2=.005,top=True)
        self.assertTrue(primary_ok(dict(valid=True),old))
        self.assertFalse(primary_ok(dict(valid=False),old))
        self.assertFalse(primary_ok(dict(valid=True),dict(old,top=False)))
        self.assertFalse(primary_ok(dict(valid=True),dict(old,rel_l2=.005001)))
        self.assertFalse(primary_ok(dict(valid=True),dict(old,finite=False)))


class Decisions(TestCase):
    def test_thresholds(self):
        self.assertEqual((ENDPOINTS,K),(240,2))
        self.assertEqual(label(True,True,1.,1.01),"unresolved")
        self.assertEqual(label(True,True,1.011,1.03),"loss")
        self.assertEqual(label(True,True,.981,.989),"gain")
        self.assertEqual(label(True,True,.991,1.009),"bounded")
        self.assertEqual(label(True,False,1.3,1.5,False),"unstable")
        self.assertEqual(label(True,True,1.2,1.23,False),"unresolved")
        self.assertEqual(label(True,True,.85,10/11,False),"unresolved")
        self.assertEqual(label(False,True,1.3,1.5,False),"invalid")

    def test_paired(self):
        a=[1]*31
        s=measure(a,list(range(1,32)),a,list(range(31,0,-1)))
        self.assertEqual(s["ratio"],1)
        self.assertAlmostEqual(s["lo"],11/21)
        self.assertAlmostEqual(s["hi"],21/11)

    def test_endpoints_and_bad_requests(self):
        logs=[]
        status={(i,"model",l+"-"+a):dict(valid=True,mass_ok=True)
                for i in range(9) for l in LAYOUTS for a in FULL}
        values=dict(old=100,aa=100,new=102,twin=102,x4=100,first=100,rest=102)
        for r in range(3):
            if r==2:
                status[7,"model","split-first"]=dict(valid=False,mass_ok=True)
            tag=dict(model="lite_tiny",batch=1,dtype="f32",run=r)
            q=[dict(kind="time",phase="model",request=i,
                    samples={l+"-"+a:[v if l=="together" else 100]*21 for a,v in values.items()
                             for l in LAYOUTS}) for i in range(9)]
            logs.extend(calls(tag,q,status))
        comparisons=list(effects(list(reduce_batches(logs)),logs))
        self.assertEqual(len(comparisons),21)
        d={(t["layout"],t["contrast"]):t for t in comparisons}
        self.assertEqual(d["interaction","new"]["joint"],"loss")
        self.assertEqual(d["together","new"]["label"],"loss")
        self.assertEqual(d["split","new"]["label"],"bounded")
        self.assertEqual(d["split","first"]["label"],"invalid")
        self.assertEqual(d["together","geometry"]["label"],"gain")
        self.assertEqual(d["together","new"]["band2"],"unresolved")
