from unittest import TestCase
import numpy as np
from .switch_steps import trace
from .tail_order_design import inputs


class TestReplay(TestCase):
    def test_reconstruction(self):
        x=inputs(1,131072,40)
        for cap in (1,5):
            for direction in ("rise","fall"):
                v=x[direction]
                ids,t=trace(v,4,cap)
                self.assertEqual(list(v[0,ids[0]]),[131072,131071,131070,131069])
                self.assertEqual(t["extra"],768 if cap==1 else 0)
                self.assertEqual(t["per_max"],t["per_min"])
                self.assertEqual(t["per_max"],256 if direction=="rise" else (4 if cap==1 else 6))
                self.assertEqual(trace(v,1,cap)[1]["rescans"],0)

    def test_duplicate_thread(self):
        x=np.arange(4096,dtype=np.float32)
        x[0],x[512]=9999.,8888.
        with self.assertRaises(AssertionError):
            trace(x,2,1)
