from unittest import TestCase
from .neighbors_limits import classify, aggregate, estimates


def input_row(**other):
    return dict(dict(low=.8,high=1.30,dhigh=3.,printed_fast=1,gain=0,joint_gain=0,
                     stable=1,loss=0,joint_loss=0,plus2=0,joint_plus2=0),**other)


class OuterBounds(TestCase):
    def test_ties(self):
        self.assertEqual(classify(input_row(),input_row())["reverse"],(0,0,1))
        self.assertEqual(classify(input_row(low=10/11),input_row())["reverse"],(0,0,0))
        self.assertEqual(classify(input_row(),input_row(high=1.2))["loss"],(0,0,0))
        self.assertEqual(classify(input_row(),input_row(dhigh=2))["extra"],(0,0,0))

    def test_unknown(self):
        sample=input_row(stable=0,low="",high="",dhigh="")
        self.assertEqual(classify(sample,sample)["reverse"],(0,0,1))
        self.assertEqual(classify(input_row(printed_fast=0),sample)["reverse"],(0,0,0))
        self.assertEqual(classify(sample,input_row(high=1.1))["reverse"],(0,0,0))

    def test_aggregate(self):
        a=input_row(gain=1,joint_gain=1)
        b=input_row(loss=1,joint_loss=1,plus2=1,joint_plus2=0)
        cells={(7,0):a,(7,1):a,(7,2):b}
        links=[dict(pr=7,primary=1,origin=i,target=2,unit=1,kind="shape",before=2+2*i,
                    after=3,frame="K",overlap="new",half=0,boundary=1,small=0,
                    joint_reversal=1,reversal=1,joint_reversal2=0,reversal2=1) for i in range(2)]
        vals=aggregate(list(estimates(links,cells)))
        x,=[v for v in vals if v["pr"]=="panel" and v["sample"]=="later" and v["edits"]=="unit"]
        self.assertEqual((x["reverse_established"],x["reverse_established_prs"]),(2,1))
        self.assertEqual((x["extra_established_prs"],x["extra_outer_prs"]),(0,1))
        self.assertEqual(x["reverse_outer_destinations"],1)
