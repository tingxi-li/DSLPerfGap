from itertools import product
from unittest import TestCase
from .soft_scope_design import MODELS,sites,images,PADDING
from .soft_scope_report import RANK,FAMILY,EFFECTS,local_label,ratio_label,timing,model_cases,local_cases
from .soft_pad_design import images as split
from .soft_round_design import images as small
from .check_consumers import rank


class TestRemedy(TestCase):
    def test_inventory(self):
        self.assertEqual(len(EFFECTS),7)
        self.assertEqual(RANK,rank(31,FAMILY))
        self.assertEqual(len(sites()),144)
        self.assertEqual(set(PADDING),{t["n"] for t in sites()})
        bucket={i for r in range(4) for i in images(r)}
        self.assertEqual(len(bucket),40)
        for r in range(4):
            self.assertFalse(bucket.intersection(split(r)+small(r)))

    def test_threshold(self):
        self.assertEqual(ratio_label(1.01,1.02,True),"unresolved")
        self.assertEqual(ratio_label(.98,.99,True),"unresolved")
        self.assertEqual(local_label(True,True,1.2,1.24),"unresolved")
        self.assertEqual(local_label(True,True,.9,10/11),"unresolved")
        self.assertEqual(local_label(True,True,1.21,1.24),"loss")
        self.assertEqual(local_label(True,False,1.25,1.3),"unstable")
        self.assertEqual(local_label(False,False,1.25,1.3),"invalid")
        for n in (21,31):
            q=timing({"old":[11.264]*n,"z":[10.240]*n},"old","z")
            self.assertEqual(q["ratio"],10/11)
            self.assertAlmostEqual(q["delta"],-1.024)

    def test_two_references_and_images(self):
        network=[]
        local=[]
        for r,b in product(range(3),("old","aa")):
            rec=dict(model=MODELS[0],reference=b,run=r,base="old",arm="padguard",
                     local=1,link=1,exact=1,valid=1)
            x=timing({"x":[100]*31,"y":[80]*31},"x","y")
            local.append(dict(rec,image=str(r),site=1,role="shift",n=49,m=4,pad=0,phase="cold",stable=1,**x))
            for j in range(9):
                y=timing({"x":[100]*21,"y":[102]*21},"x","y")
                network.append(dict(rec,aa=1,request=j,image=(r,j),top=1,stock=1,relative=.004,**y))
        self.assertEqual(next(local_cases(local))["strict"],"gain")
        local[-1].update(upper=.98)
        self.assertEqual(next(local_cases(local))["strict"],"unresolved")
        self.assertEqual(next(model_cases(network))["label"],"loss")
        network[-1]["ratio"]=.994
        self.assertEqual(next(model_cases(network))["label"],"loss")
        network[-2]["ratio"]=.994
        self.assertEqual(next(model_cases(network))["label"],"unresolved")
        network[0]["valid"]=0
        self.assertEqual(next(model_cases(network))["label"],"invalid")
