from unittest import TestCase
from .device_panels import row,source,COUNT,validate


class Keys(TestCase):
    def test_separate_frames(self):
        first,last=source()
        self.assertEqual(len(first),49)
        self.assertEqual(len(last),6)
        self.assertEqual(COUNT,dict(framework=2*900,neighbors=2*2455,light=3*408,greedy=30*7))

    def test_device_placeholders_and_identity(self):
        meta=source()[1]["1676"]
        info=dict(valid="1",stable="1",label="bounded",ratio1="1.002",ratio2=".998")
        args=dict(model="tiny",batch=1)
        def key(phase,inputs,result):
            return row("greedy",meta,phase,phase=="full",1,"decode","greedy_plan.py",inputs,result)
        a=key("full",args,info)
        b=key("tail",args,info)
        c=key("full",dict(args,batch=4),info)
        d=key("full",args,dict(valid="0",label="invalid"))
        validate([a,b,c],3)
        self.assertEqual(a["fingerprint"],d["fingerprint"])
        self.assertEqual(a["gh200_label"],"")
        self.assertEqual(a["rtx6000_ada_ratio2"],"")
        self.assertEqual(d["a100_ratio2"],"")
