from unittest import TestCase

from .backend_integrity import failure,integrity


class TestStrictPaths(TestCase):
    def check(self,pr,active,arm,exact,prior=False,replay=True):
        ref=dict(old=dict(valid=True,exact=exact),stock=dict(valid=True,exact=True))
        return integrity(dict(pr=pr,active=active),"full",arm,ref,{arm:True},{arm:replay},{arm:True},prior)

    def test_earlier(self):
        point=dict(model="qwen",run=0,index=16,request=4)
        self.assertTrue(failure(point,"full"))
        self.assertFalse(failure(point,"local"))
        for k,val in (("model","q3"),("run",1),("index",17),("request",2)):
            self.assertFalse(failure({**point,k:val},"full"))
        for name in ("old","aa","new","restore","first","half"):
            self.assertEqual(self.check(3465,0,name,True,prior=True)["valid"],0)
            self.assertEqual(self.check(3465,0,name,True)["valid"],1)
            self.assertEqual(self.check(3465,0,name,False)["valid"],0)
        self.assertEqual(self.check(3465,0,"stock",True,prior=True)["valid"],1)

    def test_exact(self):
        for p in (3465,3510):
            self.assertEqual(self.check(p,1,"aa",False)["valid"],0)
            self.assertEqual(self.check(p,1,"new",False)["valid"],1)
            self.assertEqual(self.check(p,1,"new",True,replay=False)["valid"],0)
        self.assertEqual(self.check(3510,1,"restore",False)["valid"],0)
        self.assertEqual(self.check(3465,1,"restore",False)["valid"],1)
