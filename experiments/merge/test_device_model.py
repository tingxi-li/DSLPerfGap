"""Portability key coverage on all model strata, even excluded inputs."""
import unittest
from .device_model import designs,extend,fingerprint,later_inputs,validate
from .measure import jobs


class DeviceProjection(unittest.TestCase):
    def test_coverage(self):
        a=list(later_inputs())
        b=list(designs())
        validate([dict(**x,**extend({"status":"unknown"}),fingerprint=fingerprint(x)) for x in a],314)
        self.assertEqual(sum(1-t["active"] for t in a),14)
        self.assertEqual(len({t["schedule_sha"] for t in b}),4)
        self.assertEqual(len({t["manifest_sha"] for t in b}),4)
        self.assertEqual([(t["model"],t["last"]) for t in b],[("resnet",16),("tiny",1),("qwen",1.),("q3",65)])

    def test_alias(self):
        for name,path,n in (("mix_forward","mix",9),("backend_fixed","backend",6),
                            ("tuning_control","tuning",6),("mix_support","mix_support",3)):
            cases=[j for j in jobs() if j.module==name]
            self.assertEqual(len(cases),n)
            self.assertTrue(all(j.path().parent.name==path for j in cases))
