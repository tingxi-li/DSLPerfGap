"""Inference only, with independent process checks and level-specific eligibility."""
from itertools import product
from unittest import TestCase

from .proposal_design import CASES,CONFIGS,LEVELS,LOCAL,limit,requests,schedule
from .proposals_report import ALL,decisions,measurements,runs


def simulated(pivot=125,second=125,duplicate=100,valid=True,scope="detector",aa_screen=100):
    values=[]
    for r,slot in product(range(3),range(12)):
        row=dict(model="faster",mode="amp",run=r,pos=slot,slot=slot+12*r,setting="short",
                 cap=32,image_id=slot+12*r,group="faster-amp")
        for a in ALL:
            row["indices_"+a]=int(valid or a!="new" or (r,slot)!=(2,4))
            row["exact_"+a]=row["indices_"+a]
            row["same_"+a]=row["indices_"+a]
        f={a:[100]*11 for a in (LOCAL if scope=="level" else ALL)}
        f["new"]=[(70,pivot,second)[r]]*11
        f["aa"]=[aa_screen if r==0 else duplicate]*11
        values.extend(measurements(row,scope,"wall",f,0 if scope=="level" else -1))
    result={(q["arm"],q["base"]):q for q in decisions(list(runs(values)))}
    return result["new","old"]


class ProposalTests(TestCase):
    def test_independent_images(self):
        for group in CASES:
            slots=set()
            for r in range(3):
                smoke=requests(group,r,True)
                values=requests(group,r,False)
                self.assertEqual(len(smoke),3)
                self.assertEqual(len(values),36)
                self.assertEqual({k for _,k in values},set(CONFIGS))
                test={t["slot"] for t,_ in values}
                self.assertEqual(len(test),12)
                self.assertNotIn(smoke[0][0]["slot"],test)
                self.assertFalse(test & slots)
                slots|=test
            self.assertEqual(len(slots),36)

    def test_sites(self):
        self.assertEqual(limit("mobile","default"),150)
        self.assertEqual(limit("faster","long"),2000)
        self.assertEqual(limit("mask","short"),32)
        for n in LEVELS.values():
            self.assertEqual([a!=b for a,b in zip(schedule("first",n),schedule("rest",n))],[True]*n)
            self.assertEqual(schedule("first",n).count("new"),1)

    def test_order_bounds(self):
        self.assertEqual(simulated(aa_screen=120)["decision1"],"loss")
        self.assertEqual(simulated(duplicate=102)["decision1"],"unstable")
        self.assertEqual(simulated(second=99)["decision1"],"unresolved")
        self.assertEqual(simulated(valid=False)["decision1"],"invalid")
        self.assertEqual(simulated(103,103)["decision5"],"bounded")
        self.assertEqual(simulated(103,103,scope="level")["decision1"],"bounded")
        self.assertEqual(simulated(130,130,scope="level")["decision1"],"loss")
        self.assertEqual(simulated(125,125,104.5,scope="level")["decision1"],"unresolved")
