from copy import deepcopy
import unittest

from .backend_check import contrasts,decode,expect,verify_plans
from .backend_design import FULL,LABELS,REPS,assignment,documents,grid,order,verify
from .backend_report import crosswalk,edges,effects,valid_direction,verify_tokens
from .backend_source import records


def sample(q):
    return dict(plans={ph:{a:trace(q,ph,a) for a in arms} for ph,arms in LABELS.items()},
                trace={a:list(assignment(a,q["layers"])) if a!="stock" else [] for a in FULL})


def trace(q,ph,a):
    launches={}
    slots={}
    for (k,x,y,z,b),n in expect(q,ph,a).items():
        launches[f"{k}/{x}/{y}/{z}/{b or 128}/0"]=n
        slots[k]=slots.get(k,0)+n
    return dict(launch=launches,calls=slots,nodes=sum(slots.values())+2,other="d"*64)


class BackendTests(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(len(records()),4)
        self.assertEqual(len(documents()),3*REPS)
        self.assertEqual(sum(t["active"] for t in verify()),44)
        self.assertNotEqual(order("qwen",1),order("qwen",2))

    def test_launches(self):
        for t in verify():
            receipt=sample(t)
            self.assertEqual(len(list(verify_plans(t,receipt))),11)
            for ph in LABELS:
                old,new=[expect(t,ph,a) for a in ("old","new")]
                self.assertEqual(old!=new,bool(t["active"]))
                self.assertEqual(sum(old.values()),3*(1 if ph=="local" else t["layers"]))
                if t["active"]:
                    y=deepcopy(receipt)
                    y["plans"][ph]["new"]=y["plans"][ph]["old"]
                    with self.assertRaises(AssertionError):
                        list(verify_plans(t,y))
        q=grid("q3")[0]
        self.assertEqual(expect(q,"full","first")["flash",1,16,1,128],27)
        d=next(t for t in grid("qwen") if t["pr"]==3510 and t["active"])
        self.assertEqual(expect(d,"full","half")["paged",2,64,1,0],12)
        self.assertEqual(decode(trace(d,"local","restore")),expect(d,"local","old"))

    def test_labels(self):
        self.assertEqual(valid_direction(0,0,.7,.8,.99,1.01),"invalid")
        self.assertEqual(valid_direction(0,1,.7,.8,.99,1.01),"unstable")
        self.assertEqual(valid_direction(1,1,.8,.99,.99,1.01),"unresolved")
        self.assertEqual(valid_direction(1,1,.99,1.01,.99,1.01),"inside")
        self.assertEqual(valid_direction(1,1,1.03,1.05,.99,1.01),"slower")

    def test_matching(self):
        base=dict(model="q3",run=1,request=0,n=64,prefix=0,q=64,token_digest="a",inputs="x",history="z",doc="d")
        suffix=dict(base,prefix=63,q=1,inputs="y",history="s")
        verify_tokens([base,suffix,dict(suffix)])
        with self.assertRaises(AssertionError):
            verify_tokens([base,dict(suffix,token_digest="b")])
        with self.assertRaises(AssertionError):
            verify_tokens([suffix,dict(suffix,history="p")])

    def test_edges(self):
        tasks={(t["model"],t["index"]):t for t in grid("q3")}
        obs=[]
        for q in tasks.values():
            for phase in LABELS:
                for base,arm in contrasts(phase):
                    for r in range(3):
                        for j in range(REPS):
                            time=q["n"]+2*j
                            greater=int(q["q"]==64)
                            v=time+greater*30
                            obs.append(dict(**q,run=r,request=j,doc=str(j),phase=phase,arm=arm,base=base,
                                            delta=v-time,ratio=v/time,aa=1,aa_delta=0,old_us=time,new_us=v,
                                            valid=1,pred=1 if phase=="full" else "",exact=1-greater))
        runs,results=effects(obs,tasks)
        self.assertEqual(len(list(crosswalk(results))),29)
        self.assertEqual(len(runs),3*len(results))
        contrast=list(edges(obs))
        self.assertEqual(len(contrast),5*(len(contrasts("local"))+len(contrasts("full"))))
        self.assertEqual({t["direction"] for t in contrast if t["first"]==64 and t["pr"]==3465},{"decrease"})
        self.assertEqual({t["direction"] for t in contrast if t["first"]==63},{"increase"})
        self.assertEqual({t["direction"] for t in contrast if t["pr"]==3510},{"unresolved"})
