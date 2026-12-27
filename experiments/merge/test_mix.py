"""Cost and design checks for eight-slot mixture schedules."""
from collections import Counter
from itertools import product
from unittest import TestCase

from .mix_check import examine
from .mix_design import ARMS,B,MODELS,PRED,SETS,SHAPES,route,trials,validate
from .mix_report import crossings,decision,group_predictions,linked,priors,predict,runs,summarize
from .design import read


class TestMix(TestCase):
    def test_origins(self):
        self.assertEqual(validate(),3168)
        p=priors(read(PRED))
        self.assertEqual({m:int(B*v["p"]) for m,v in p.items()},{"resnet":6,"tiny":1,"qwen":1})
        for name,value in p.items():
            self.assertAlmostEqual(predict(value,value["p"]*B,"new")[0],0)
            self.assertEqual(predict(value,0,"route_vs_new")[0],0)
            self.assertEqual(predict(value,B,"route")[0],0)

    def test_permutations(self):
        for m,r,g in product(MODELS,range(3),range(SETS)):
            s=list(trials(m,r,g))
            self.assertEqual(len(s),14*8)
            index={(v["shift"],v["k"],v["style"]):v for v in s}
            self.assertEqual(len(index),len(s))
            for k,style in SHAPES:
                counts=Counter()
                for i in range(B):
                    v=index[i,k,style]
                    self.assertEqual(set(v["order"]),set(ARMS))
                    items=v["sequence"]
                    self.assertEqual(sorted(j for j,_ in items),list(range(B)))
                    self.assertEqual(sum(value for j,value in items),k)
                    counts.update(j for j,value in items if value)
                    if style=="group":
                        self.assertEqual(dict(items),dict(index[i,k,"spread"]["sequence"]))
                        self.assertEqual(sum(a[1]!=b[1] for a,b in zip(items,items[1:])),1)
                self.assertEqual([counts[j] for j in range(B)],[k]*B)

    def test_contrasts(self):
        checks,obs=[],[]
        anchors={"resnet":dict(a=100,b=100,d0=-20,d1=40,p=1/3)}
        for r,g in product(range(3),range(SETS)):
            meta=dict(pr=1112,model="resnet",run=r,group=g)
            checks.extend(dict(**meta,endpoint=i,valid=1) for i in range(2))
            trace=list(trials("resnet",r,g))
            u=[]
            for q in trace:
                k=q["k"]
                choice={a:[route(a,j) for _,j in q["sequence"]] for a in q["order"]}
                dt={"old":800,"aa":800,"new":800+40*k-20*(8-k),"route":800-20*(8-k)}
                times={a:dt[a]+int(q["style"]=="group")*8 for a in q["order"]}
                row=dict(**q,**meta,inner=B,phase="sequence",choice=choice,samples=times)
                u.append(row)
            examine(trace,u,[dict(shift=i,wall_s=.9) for i in range(B)])
            obs.extend(u)
        rows=list(linked(checks,obs))
        z=list(summarize(list(runs(group_predictions(rows,anchors)))))
        self.assertEqual(len(z),81)
        self.assertEqual(sum(q["confirmed"] for q in crossings(z,anchors)),2)
        for q in z:
            if q["style"]=="spread":
                self.assertAlmostEqual(q["forecast_gap"],0)
            if q["contrast"].startswith("order_"):
                self.assertEqual(q["pct"],0 if q["contrast"]=="order_effect" else 1)
        checks[-1]["valid"]=0
        obs2=list(linked(checks,obs))
        z2=list(summarize(list(runs(group_predictions(obs2,anchors)))))
        self.assertTrue(all((q["material"]=="invalid")==bool(q["k"]) for q in z2))

    def test_threshold(self):
        for args,want in (((True,True,-1,1,1),"inside"),((True,True,-2,-1,1),"unresolved"),
                          ((False,True,1.2,1.3,1),"invalid"),((True,False,-2,-1.5,1),"unstable"),
                          ((True,True,.02,.03,0),"higher"),((True,True,-1.1,-1.01,1),"lower")):
            self.assertEqual(decision(*args),want)
