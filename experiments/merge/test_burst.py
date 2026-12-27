from unittest import TestCase
from .burst_design import EXCLUDED,GROUPS,SCHEDULES,compare_nodes,order,values
from .burst_report import matched,summarize_time
from .framework_design import BASE,inp_seed


class BurstTests(TestCase):
    def test_design(self):
        samples=[x for g in GROUPS for x in order(g,0)]
        self.assertEqual(len(samples),846)
        self.assertEqual(sum(x["core"] for x in samples),37*17)
        self.assertEqual(len({x["pr"] for x in samples}),37)
        self.assertFalse(any(x["pr"] in EXCLUDED for x in samples))
        s={inp_seed(x,i) for x in samples for i in range(4)}
        t={values(x,i) for x in samples for i in range(4)}
        self.assertFalse(s&t)

    def test_capture(self):
        c=dict(pr=6842,n=128)
        n=dict(kind=0,kernel="LN",block=[32,1,1],grid=[128,1,1],shared=0,status=0)
        single={a:[n] for a in BASE}
        long={a:[n]*8 for a in BASE}
        compare_nodes(c,single,long)
        long["new"][-1]=dict(n,grid=[127,1,1])
        with self.assertRaises(AssertionError):
            compare_nodes(c,single,long)

    def test_units(self):
        for phase,(prep,n) in SCHEDULES.items():
            t=dict(samples={a:[v*n]*31 for a,v in zip(BASE,(12.,12.,24.))},phase=phase,inner=1,
                   prep=prep,calls=n,order=[list(BASE)]*31,wall_s=.2)
            rec=summarize_time(dict(setup_s=.1),t)
            self.assertEqual((rec["old_us"],rec["ratio"],rec["other_ratio"],rec["delta"]),(12,2,2,12))
            self.assertEqual(rec["stable"],1)
            with self.assertRaises(AssertionError):
                summarize_time(dict(setup_s=.1),dict(t,calls=n+1))

    def test_matched_is_same_descriptor(self):
        row=dict(phase="repeat",pr=100,primary=1,selected=0,valid=16,original=1,labelled=1,
                 matched=0,intersection=0,original_pr=1,harm=1,gain=2,floor=0,robust=0,floor_pr=0,
                 robust_pr=0,gain_to_loss=1,loss_to_gain=0)
        tab=list(matched([row]))
        self.assertTrue(all(x["retained"]==1 and not x["intersection"] and x["lost"]=="100" for x in tab))
