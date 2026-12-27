import unittest
from .decode_split_edges import EDGES,labels,transitions
from .decode_split_design import LENGTHS
from .decode_split_report import direction


class TestDecodeEdges(unittest.TestCase):
    def test_request_matching(self):
        obs=[]
        refs=[]
        status=[]
        for n in LENGTHS:
            status.append(dict(model="test",copies=16,n=n,contrast="change",valid=1,stable=int(n!=255)))
            for r in range(3):
                for i in range(5):
                    h=dict(model="test",run=r,n=n,request=(i+n)%5)
                    v=h["request"]*13+r
                    refs.append(dict(h,doc=str(r*5+h["request"])))
                    old=[v+n,v+2+n,v+n]
                    new=[v+2*n,v+3*n,v+2*n]
                    alt=[v+2*n+.05]*3
                    obs.append(dict(h,copies=16,samples=dict(old=old,new=new,aa=old,bb=alt,
                                    undo=old,s8=new,s16=new,s32=new)))
        table=list(transitions(obs,refs))
        self.assertEqual(EDGES,((64,65),(255,256),(256,257),(4096,4097)))
        s=list(labels(table,status,direction))
        self.assertEqual(len(s),36)
        v,=[t for t in s if t["contrast"]=="change" and t["first"]==256]
        self.assertEqual(v["alternatives"],16)
        self.assertAlmostEqual(v["delta"],1.)
        self.assertAlmostEqual(v["lo"],.95)
        self.assertAlmostEqual(v["hi"],1.05)
        self.assertEqual(v["half"],"higher")
        self.assertTrue(all(t["sign"]=="unstable" for t in s if t["first"]==255))
        refs[-1]["doc"]="wrong"
        with self.assertRaises(AssertionError):
            list(transitions(obs,refs))
