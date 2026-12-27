"""Boundary estimators, source edits and observed launches are CPU-auditable."""
import unittest

from .spread_build import intervene
from .spread_design import (CANDIDATES,LOCAL,MENU,PARTITIONS,geometry,order,segments)
from .spread_report import validate
from .zoo_contrasts import pairs,same_request,sign_test
from .zoo_design import menu


class CopyChecks(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(len(CANDIDATES),12)
        self.assertEqual(len(set(order(1,False))),63)
        self.assertEqual(len(set(MENU)-set(menu(10))),1)
        for b,s in MENU:
            for p in PARTITIONS:
                v=segments(b*s,p)
                self.assertEqual(v[0][0],0)
                self.assertEqual(v[-1][-1],b*s)
                self.assertTrue(all(x[1]==y[0] for x,y in zip(v,v[1:])))
                self.assertTrue(all(lo<hi for lo,hi in v))
        for n,v in ((1022,2),(1023,1),(1024,4),(1025,1)):
            self.assertEqual(geometry(n,"merged")["vector"],v)
            self.assertEqual(geometry(n,"cap2")["vector"],min(v,2))
        self.assertEqual(geometry(1024,"split128"),dict(vector=4,gx=1,gy=128))

    def test_edit(self):
        code="if (num_input_elements % 4 == 0 || 0) {} else if (num_input_elements % 2 == 0) {}"
        self.assertEqual(intervene(code,"scalar").count("false"),2)
        self.assertEqual(intervene(code,"cap2").count("false"),1)
        with self.assertRaises(AssertionError):
            intervene(code,"split1")

    def test_vector_audit(self):
        rows={}
        for arm in LOCAL:
            p=geometry(1024,arm)
            v=p["vector"]
            name="IdEE" if v==1 else f"aligned_vectorIdLi{v}E"
            rows[arm]=dict(kind=0,status=0,block=[256,1,1],shared=0,
                           grid=[p["gx"],p["gy"],1],kernel="_TileMemcpyKernel"+name)
        validate(1024,rows)
        rows["split128"]["grid"][1]=127
        with self.assertRaises(AssertionError):
            validate(1024,rows)

    def test_matches(self):
        self.assertEqual(len(list(pairs())),12)
        for kind,(b,s),(c,t) in pairs():
            self.assertEqual(same_request(2,3,b,c),min(b,c))
            if kind=="equal_elements":
                self.assertEqual(b*s**2,c*t**2)
            else:
                self.assertEqual(b,c)
                self.assertEqual(abs(s-t),1)
        self.assertEqual(sign_test([0]*14),1)
        self.assertEqual(sign_test([1]*14),2/2**14)


if __name__=="__main__":
    unittest.main()
