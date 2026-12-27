from fractions import Fraction as Q
from unittest import TestCase
from .consumer_warnings import row,summary


def cases(key,edited):
    t=dict(pr=key,url="u",sample="later",study="original",settings=4,edited_inputs=31,tested=32,
           held_loss=1,edited_loss=int(edited),observed=int(edited),
           loss=1,gain=1,invalid=1,unresolved=1,unstable=0,bounded=0)
    a=["silent","located","other_alarm"] if edited else ["none_on_grid"]*3
    v=[]
    for r,x in enumerate(a):
        v.append(dict(round=str(r),status=x,gate=int(r!=1),alarm=int(r>0),tests=2,located=int(x=="located"),
                      trigger="" if r==0 else "1",suite_s=1,both_s=4,stop_s=4,joint=0))
    return t,v


class CoverageBudget(TestCase):
    def test_alarm(self):
        a=row(*self.work("123",True))
        b=row(*self.work("333",False))
        self.assertEqual((a["one"],a["four"],a["full"]),(Q(1,4),1,1))
        self.assertEqual(a["alarm"],Q(2,3))
        self.assertEqual(a["located"],Q(1,3))
        self.assertEqual(a["after_gate"],0)
        self.assertEqual(b["none_on_grid"],1)
        z=summary([a,b],"all","one")
        self.assertEqual(z["positive"],Q(1,2))
        self.assertEqual(z["none_on_grid"],Q(1,4))
        self.assertEqual(z["located"],Q(1,12))
        self.assertEqual(z["all_suite_s"],2)
        self.assertEqual(z["all_stop_s"],8)
        self.assertEqual(z["either"],Q(1,2))
        self.assertEqual(z["edited"],Q(1,4))

    @staticmethod
    def work(p,flag):
        t,x=cases(p,flag)
        return t,"path",x

    def test_not_a_new_pr(self):
        t,r,jobs=self.work("123",True)
        repeated=row(t,r,jobs)
        with self.assertRaises(AssertionError):
            summary([repeated,repeated],"all","one")
        jobs[1]["located"]=0
        with self.assertRaises(AssertionError):
            row(t,r,jobs)
