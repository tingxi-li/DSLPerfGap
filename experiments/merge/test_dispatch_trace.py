"""R. No model checkpoint, released trace arrays or GPU is needed."""
import unittest

import numpy as np

from .dispatch_trace_design import ARMS,FAMILIES,PHASES,SWEEPS,design,source_width
from .dispatch_trace_report import mechanisms,rates,running_effect,summarize
from .dispatch_trace_source import check


class Routed(unittest.TestCase):
    def test_selection(self):
        z=[q for k in FAMILIES for r in range(3) for q in design(k,r)]
        self.assertEqual(len({q["prompt"] for q in z}),18)
        self.assertEqual(sum(q["decode"] for q in z),16844)
        self.assertEqual(sum((1+q["decode"])*q["layers"] for q in z),636916)
        self.assertEqual(len(check()),3)
        for q in z:
            self.assertEqual(source_width(q,"decode","narrow"),32)
            self.assertEqual(source_width(q,"decode","no_sort"),q["experts"])
            self.assertEqual(source_width(q,"prefill","both"),q["experts"])

    def test_transition(self):
        z=running_effect(-1,np.tile([2,-3,6,1],(SWEEPS,1)))
        self.assertEqual(z["first_flip"],1)
        self.assertEqual(z["sustained_flip"],3)
        z=running_effect(-1,np.tile([2,-3,6,-9],(SWEEPS,1)))
        self.assertIsNone(z["sustained_flip"])

    def test_units(self):
        items=[]
        for r in range(3):
            for q in design("qwen36",r):
                times,mem,trajectories=[],[],{}
                for k in ARMS:
                    for ph in PHASES:
                        old=100 if ph=="prefill" else 200
                        change=(-10 if ph=="prefill" else 20) if k=="new" else 0
                        for _ in range(2):
                            mem.append(dict(phase=ph,arm=k,requested_peak=130,allocated_peak=160,
                                            requested_kept=90,requested_temporary=40))
                        for _ in range(1 if ph=="prefill" else SWEEPS):
                            times.append(dict(phase=ph,arm=k,valid=True,old_us=old,us=old+change,
                                              ratio=(old+change)/old))
                    trajectories["qwen36",r,q["request"],k]={}
                items.extend(summarize(q,times,mem,trajectories,True))
        self.assertEqual(len(list(mechanisms(items))),3*18)
        z,=[v for v in rates(items) if v["split"]=="holdout" and v["arm"]=="new" and v["phase"]=="total"]
        self.assertEqual(z["loss"],12)
        self.assertAlmostEqual(z["ratio"],310/300)
