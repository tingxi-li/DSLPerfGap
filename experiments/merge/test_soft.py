"""Offline tests of K3a.""" 
import unittest

from .soft_build import FIRST,NEXT
from .soft_check import FAMILY
from .soft_design import ARMS,PAIRS,path,verify
from .soft_report import effects,summary
from .stats import lower_rank


class LaunchTests(unittest.TestCase):
    def test_switches(self):
        self.assertEqual(len(verify()),260)
        self.assertEqual(lower_rank(31,FAMILY),3)
        self.assertEqual(path(FIRST,"old",1025),("general",128,512))
        self.assertEqual(path(FIRST,"wide",1025),("general",1024,4096))
        self.assertEqual(path(FIRST,"small",1025),("general",128,16))
        self.assertEqual(path(FIRST,"new",1028),("shared",1024,4240))
        self.assertEqual(path(FIRST,"new",1028,off=1),("general",1024,128))
        self.assertEqual(path(FIRST,"new",12256),("general",1024,128))
        self.assertEqual(path(FIRST,"small",12256),("shared",512,49088))
        self.assertEqual(path(FIRST,"small_generic",12256),("general",512,64))
        self.assertEqual(path(NEXT,"warp1024",1025)[0],"register")
        self.assertEqual(path(NEXT,"no_reg",1025)[0],"persistent")
        self.assertEqual(path(NEXT,"both",1025)[0],"general")
        self.assertEqual(path(NEXT,"new",9216)[0],"register")
        self.assertEqual(path(NEXT,"no_reg",9216)[0],"shared")
        self.assertEqual(path(NEXT,"new",9217),path(NEXT,"no_reg",9217))
        for p in ARMS:
            self.assertEqual({v for x in PAIRS[p] for v in x}|{"aa"},set(ARMS[p]))

    def test_rescue_claim(self):
        cells=[]
        for u,v in PAIRS[FIRST]:
            slow=v in ("new","wide")
            cells.append(dict(pr=FIRST,index=1,phase="evict",valid=1,stage="sweep",before=u,after=v,
                          m=1024,n=1025,dtype="fp32",xoff=0,source="general",target="general",
                          same_route=1,delta=10,ratio=2 if slow else 1,sim_hi=2 if slow else 1,
                          harmed=int(slow),robust=int(slow),safe=int(not slow),gain=0))
        pairs=list(effects(cells))
        self.assertTrue(all(x["rescued"] and x["both"] for x in pairs))
        self.assertTrue(all(not x["strong"] for x in pairs))
        self.assertEqual(sum(x["rescued"] for x in summary(pairs) if x["subset"]=="all"),2)
        for row in cells:
            row["safe"]=0
        self.assertTrue(all(not x["rescued"] and x["inconclusive"] for x in effects(cells)))


if __name__=="__main__":
    unittest.main()
