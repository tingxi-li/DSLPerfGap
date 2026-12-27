from unittest import TestCase
from .nms_peak import decision, paired


class TestPeaks(TestCase):
    def test_exact(self):
        for label in ("invalid","inactive","unstable"):
            self.assertEqual(decision(label,[0],[1]),label)
        self.assertEqual(decision("loss",[0,1],[3,2]),"aa_mismatch")
        self.assertEqual(decision("loss",[0,0],[0,0]),"identical")
        self.assertEqual(decision("gain",[0,0],[1,0]),"higher")
        self.assertEqual(decision("open",[0,0],[0,-1]),"lower")
        self.assertEqual(decision("bounded",[0,0],[-1,1]),"mixed")

    def test_total(self):
        def compare(rpn,roi,full):
            obs=[dict(model="faster",config="test",pr=3426,phase=p,memory=d,time="open")
                 for p,d in (("rpn",rpn),("roi",roi),("full",full))]
            return next(paired(obs))
        self.assertEqual(compare("higher","inactive","identical")["local_only"],1)
        self.assertEqual(compare("identical","identical","lower")["full_only"],1)
        self.assertEqual(compare("higher","lower","mixed")["both"],1)
        self.assertEqual(compare("identical","inactive","identical")["neither"],1)
        self.assertEqual(compare("invalid","higher","higher")["usable"],0)
        self.assertEqual(compare("lower","unstable","higher")["usable"],0)
        self.assertEqual(compare("lower","inactive","aa_mismatch")["usable"],0)
