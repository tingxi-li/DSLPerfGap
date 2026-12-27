from itertools import product
from unittest import TestCase

from .residency_design import ARMS,CONTRAST,GROUPS,check,schedule
from .residency_report import RANK,decide,effect,label


class ResidencyTests(TestCase):
    def test_placements(self):
        grid=check()
        self.assertEqual(len(grid),288)
        self.assertEqual(sum(c["extra"] for c in grid),112)
        self.assertEqual(RANK,3)
        self.assertEqual({v["m"]:v["extra"] for v in grid if 323<=v["m"]<=433},
                         {323:0,324:0,325:1,378:1,431:1,432:1,433:0})
        self.assertTrue(all(len(schedule(g,r))==72 for g,r in product(GROUPS,range(4))))
        for a,k,d in CONTRAST.values():
            self.assertNotEqual(a,k)
            self.assertNotEqual(k,d)
            self.assertEqual(ARMS[k],ARMS[d])

    def test_boundaries(self):
        self.assertEqual(label(1.20,1.50,True),"unresolved")
        self.assertEqual(label(1.21,1.30,False),"unstable")
        self.assertEqual(label(.98,1.001,True),"bounded")
        self.assertEqual(label(.95,1.001,True),"unresolved")

    def test_joint(self):
        vals={k:dict(label="loss" if k in ("before","declaration","restrict") else "bounded") for k in CONTRAST}
        self.assertEqual(effect(vals)["joint"],1)
        vals["below"]["label"]="loss"
        self.assertEqual(effect(vals)["joint"],0)
        vals["below"]["label"]="bounded"
        vals["after"]["label"]="unresolved"
        self.assertEqual(effect(vals)["joint"],0)
        self.assertEqual(effect(vals)["crossing"],1)

    def test_matched(self):
        s=[]
        for r,j in product(range(3),range(2)):
            z=1.25 if r>0 else .82
            s.append(dict(run=r,ref=j,active0=4,active1=3,space0=30000,space1=30001,stable=1,
                          ratio=z,lo=z-.02,lower=z-.06,hi=z+.02,upper=z+.07,delta=4,old_us=16,
                          new_us=20,delta_lo=3,floor=2.9))
        self.assertEqual(decide(s)["label"],"loss")
        self.assertEqual(decide(s)["strict"],"unresolved")
        s[-1]["lo"]=1.19
        self.assertEqual(decide(s)["label"],"unresolved")
        s[-1]["stable"]=0
        self.assertEqual(decide(s)["label"],"unstable")

    def test_void_pointer_array(self):
        import ctypes as C
        from unittest.mock import patch
        from . import residency_driver as d
        raw=[bytes([i,0,i+1])+bytes(i+1) for i in range(10)]
        buffers=[C.create_string_buffer(x,len(x)) for x in raw]
        pointers=(C.c_void_p*len(buffers))(*(C.addressof(b) for b in buffers))
        p=d.ParametersV2()
        p.func=432
        p.args=C.cast(pointers,C.c_void_p).value
        with patch.object(d,"sizes",return_value=list(map(len,raw))):
            copied=d.parameters(p)
            self.assertEqual(copied,raw)
            buffers[0][0]=100
            self.assertEqual(copied,raw)
            self.assertNotEqual(d.parameters(p),raw)
