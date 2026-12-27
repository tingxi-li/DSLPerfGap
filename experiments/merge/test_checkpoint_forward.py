import unittest
from random import Random

from .checkpoint_forward_design import (ARMS,LAYOUTS,BLOCKS,coordinate,frame,layout,ordering,
                                        verify_plans,REPS,select)
from .checkpoint_forward_check import events,shuffle
from .checkpoint_forward_report import trials,summarize,results


class ForwardTest(unittest.TestCase):
    def test_frame(self):
        self.assertEqual(len(frame()),5)
        for k,c in frame().items():
            vec=coordinate(k)["vectors"]
            self.assertEqual(len(vec),2*c["calls"])
            self.assertEqual(c["reg"]+c["payload"],c["calls"])
            self.assertEqual(sorted(ordering(k,1)),list(range(REPS)))
        self.assertEqual(select("payload_select",True),"old")
        self.assertEqual(select("reg_select",False),"new")

    def test_assignment_graph(self):
        k="g10p"
        cfg=coordinate(k)["vectors"]
        seq=sorted(set(key.rsplit(".",1)[0] for key in cfg))
        plans={x:[dict(name=n,shape=[1,cfg[n+".weight"]["width"]],stride=[1,1],
                       contiguous=True,mod=0,postmod=0,wmod=cfg[n+".weight"][x],bmod=cfg[n+".bias"][x])
                  for n in seq] for x in LAYOUTS}
        nodes={}
        for a in ARMS:
            delta=frame()[k][layout(a)] if a.endswith("_new") else 0
            nodes[a]=dict(nodes=200+delta,affine=delta,moments=delta,vector=len(seq)-delta,other="abc")
        z=verify_plans(k,plans,nodes)
        self.assertEqual(z["reg_new"]["changed"],25)
        self.assertEqual(z["payload_new"]["changed"],0)
        nodes["reg_new"]["vector"]+=1
        with self.assertRaises(AssertionError):
            verify_plans(k,plans,nodes)

    def test_order(self):
        g=Random(789)
        labels=shuffle(g)
        d=dict(kind="time",phase="full",inner=1,prep=None,wall_s=.3,samples={a:[8.]*BLOCKS for a in labels},
               order=[shuffle(g,labels) for _ in range(BLOCKS)])
        rand=Random(789)
        self.assertEqual(events(d,shuffle(rand),rand),d["samples"])
        d["order"].reverse()
        rand=Random(789)
        with self.assertRaises(AssertionError):
            events(d,shuffle(rand),rand)

    def test_double_difference(self):
        obs=[]
        for r in range(3):
            for i in range(REPS):
                t={v:[100.]*BLOCKS for v in ARMS}
                t["reg_new"]=[121.]*BLOCKS
                t["payload_new"]=[92.]*BLOCKS
                obs.extend(trials(dict(run=r,request=i,valid=1,model="g10p"),t))
        out=list(results(list(summarize(obs,("ratio","delta")))))
        actual,=[t for t in out if t.get("expected")]
        self.assertEqual((actual["delta"],actual["match"]),(-29.,1))
        for t in obs:
            if t["run"] and t["layout"]=="reg" and t["arm"]=="aa":
                t["ratio"]=1.016
        drift=list(results(list(summarize(obs,("ratio","delta")))))
        self.assertTrue(all(v["direction"]=="unstable" for v in drift))
