from unittest import TestCase

from .public_chain import condition,state,summary


class Bridge(TestCase):
    def test_missing(self):
        base=dict(selected="0",settings="",loss="")
        self.assertEqual(state(base),"unmeasured")
        x=dict(selected="1",settings="8",gain="2",loss="0",bounded="5")
        self.assertEqual(state(x),"incomplete")
        self.assertEqual(state(dict(x,loss="1")),"loss")
        self.assertEqual(state(dict(x,gain="3")),"within_or_gain")

    def test_misses(self):
        inputs={k:dict(loss=0) for k in "abc"}
        self.assertEqual(condition("ab",inputs,"a"),"none_on_grid")
        inputs["c"]["loss"]=1
        self.assertEqual(condition("ab",inputs,"a"),"not_selected")
        self.assertEqual(condition("ac",inputs,None),"silent")
        self.assertEqual(condition("ac",inputs,"a"),"other_alarm")
        self.assertEqual(condition("ac",inputs,"c"),"located")

    def test_unique(self):
        rows=[]
        ref={}
        for k in range(4):
            ref[k,"random"]=dict(located=.25)
            for r in range(3):
                rows.append(dict(sample="first",policy="random",selected=(k<2),pr=k,round=r,
                                 model="loss" if not k else "unmeasured",status="silent" if r else "located",
                                 located=int(not r),gate=1,alarm=int(not r),new_location=0,joint=0,tests=2,
                                 suite_s=1.,both_s=.5,stop_s=.25))
        all_prs,chosen,harm=summary(rows,ref)
        self.assertEqual(chosen["n"],2)
        self.assertEqual(harm["n"],1)
        self.assertEqual(all_prs["any_round"],4)
        self.assertEqual(chosen["stop_s"],.5)
        self.assertAlmostEqual(harm["located"],1/3)
        self.assertEqual(harm["replay"],.25)
