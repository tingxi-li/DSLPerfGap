"""Submission diagnostics must not promote a partial head start to a full one."""
from unittest import TestCase

from .clock_design import N,ROUNDS,schedule,SHAPES
from .mlp_queue_design import names,plan,DELAY
from .mlp_queue_report import collect,observe
from .test_clock_report import check,make


class Module(TestCase):
    def test_activation(self):
        self.assertEqual(names(14),["model.layers.14.mlp."+s+"_proj" for s in ("gate","up","down")])
        self.assertEqual(DELAY,1215*1000*8)
        for h in SHAPES:
            self.assertNotEqual(plan(1949,"qwen",1,h),schedule(1949,"qwen",1,h))

    def test_event(self):
        spec=dict(pr=1949,model="qwen",shape=16)
        checks=[]
        rows=[]
        for r in ROUNDS:
            for j in range(N):
                sample=check()
                del sample["same_top1"],sample["predictions"]
                q,g=observe(dict(**spec,run=r,request=j),sample,make())
                checks.append(q)
                rows.extend(g)
        effects,values=collect(spec,checks,rows)
        self.assertEqual(values["eager_before_after"],"gain_loss")
        self.assertEqual(values["eager_confirmed"],1)
        self.assertEqual(values["graph_confirmed"],0)
        self.assertEqual(values["blocks"],180)
        self.assertTrue(all("matched" not in e for e in effects))
        checks[-1]["eager_aa"]-=1
        _,incomplete=collect(spec,checks,rows)
        self.assertEqual(incomplete["eager_before_after"],"gain_loss")
        self.assertEqual(incomplete["eager_ready"],0)
        self.assertEqual(incomplete["eager_confirmed"],0)
        checks[0]["valid"]=0
        _,invalid=collect(spec,checks,rows)
        self.assertEqual(invalid["eager_before_after"],"invalid")
