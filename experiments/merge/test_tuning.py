from unittest import TestCase

from .tuning_check import edges,check_plan
from .tuning_design import ARMS,MODELS,WARPS,decode,plan,schedule
from .tuning_report import measured


class TestConfiguration(TestCase):
    def test_schedule(self):
        for m in MODELS:
            n=0
            for r in range(3):
                z=schedule(m,r)
                self.assertEqual(sorted(t["n"] for t,_ in z),[64,1024,4096])
                for t,order in z:
                    self.assertEqual(sorted(order),list(range(5)))
                    self.assertFalse(t["active"])
                    n+=len(order)
            self.assertEqual(n,45)

    def test_timing(self):
        values={a:[float(decode(a)[1])]*15 for a in ARMS}
        t=list(measured(dict(samples=values,phase="full",valid=dict.fromkeys(ARMS,1))))
        self.assertEqual(len(t),24)
        for row in t:
            a,b=[decode(row[k])[1] for k in ("start","end")]
            self.assertEqual(row["ratio"],b/a)
            self.assertEqual(row["first_aa"],1)
            self.assertEqual(row["last_aa"],1)

    def test_sizes(self):
        q=plan("qwen")[0]
        for arm in ARMS:
            block=32*decode(arm)[1]
            t=dict(phase="local",arm=arm,trace=dict(calls=dict(paged=1,reduce=1,write=1),
                launch={f"paged/2/4/1/{block}/0":1,"reduce/1/14/1/128/0":1,"write/2/1/2/128/0":1},
                other="a"*64,nodes=4))
            self.assertEqual(check_plan(t,q)["threads"],block)
            t["arm"]="old4" if block!=128 else "new16"
            with self.assertRaises(AssertionError):
                check_plan(t,q)

    def test_different(self):
        t={}
        for name in ("old","new"):
            for w in WARPS:
                h="1"*64 if w==8 else "a"*64
                t[name+str(w)]=[["a"*64,"a"*64],["a"*64,h],[h,h]]
        obs=list(edges(dict(traces=t),3))
        self.assertEqual(len(obs),7)
        self.assertEqual(sum(x["first_output"]==1 for x in obs),2)
        self.assertEqual(sum(x["same_input_different_result"] for x in obs),2)
        self.assertEqual(sum(x["first_input"]==2 for x in obs),2)
