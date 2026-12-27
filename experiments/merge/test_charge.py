"""S. An independent step-by-step enumeration checks the weighted subset calculation."""
from itertools import permutations
import math
import unittest

import numpy as np

from .charge import Input,NANO,STEPS,FIELDS,statistics
from .policies import first_alarms


def simple(items,order,key,rule):
    unit,limit=key
    cap=round(limit*NANO) if unit=="seconds" else 10**18
    k=limit if unit=="queries" else len(order)
    z=dict.fromkeys(FIELDS,0)
    cost=0
    for j in order:
        if cost>=cap or z["started"]==k:
            break
        q=items[j]
        z["started"]+=1
        cost+=q.costs[0]
        if cost>cap:
            break
        z["completed"]+=1
        if not q.alarm:
            continue
        z["alarms"]+=1
        z["located"]+=q.label
        if rule=="alert":
            break
        for duration in q.costs[1:]:
            if cost>=cap:
                break
            z["repeat_calls"]+=1
            cost+=duration
        else:
            if cost<=cap:
                z["verified"]+=q.label
                z["cleared"]+=not q.label
                if rule=="resume" and not q.label:
                    continue
        break
    z.update(seconds=cost/NANO,over=int(cost>cap),over_s=max(0,cost-cap)/NANO,
             found=z["located"] if rule=="alert" else z["verified"],
             open=z["alarms"]-z["verified"]-z["cleared"],calls=z["started"]+z["repeat_calls"])
    z["miss"]=int(any(q.label for q in items))-z["found"]
    return z


class ChargeTests(unittest.TestCase):
    def test_weighted(self):
        items=[Input(False,True,(5,2,2)),Input(True,False,(7,2,1)),Input(False,False,(1,2,2)),
               Input(True,True,(2,3,4)),Input(True,True,(9,1,2)),Input(True,False,(1,2,2))]
        limits=[("queries",k) for k in (1,2,5,7)]+[("seconds",v/NANO) for v in (1,5,7,9,10,11,12,21,40)]
        for rule in STEPS:
            exact=statistics(items,rule,limits=limits)
            for key in limits:
                truth=[simple(items,p,key,rule) for p in permutations(range(6))]
                for fld in FIELDS:
                    self.assertAlmostEqual(exact[key][fld],math.fsum(q[fld] for q in truth)/len(truth),places=12)
            for p in [list(range(6)),list(reversed(range(6)))]:
                out=statistics(items,rule,p,limits)
                for key in limits:
                    for f,v in simple(items,p,key,rule).items():
                        self.assertAlmostEqual(out[key][f],v,places=14)

    def test_original(self):
        alarms=[0,1,1,0,0]
        labels=[0,0,1,0,1]
        costs=[2,1,2,1,1]
        items=[Input(a,b,(c*NANO,2,3)) for a,b,c in zip(alarms,labels,costs)]
        base=np.array(list(permutations(range(5))))
        for (unit,k),result in statistics(items,"alert").items():
            earlier=first_alarms(base,alarms,labels,costs,unit,k)
            for new,old in (("seconds","seconds"),("started","cases"),("completed","completed"),
                            ("located","located"),("alarms","alarm"),("over","over"),("over_s","over_s")):
                self.assertAlmostEqual(result[new],earlier[old])

    def test_right_censoring(self):
        q=[Input(True,True,(10,20,30))]
        for t,expected in ((10,(1,1,0)),(30,(1,2,0)),(60,(1,3,1))):
            z=statistics(q,"resume",limits=[("seconds",t/NANO)])["seconds",t/NANO]
            self.assertEqual((z["alarms"],z["calls"],z["verified"]),expected)
