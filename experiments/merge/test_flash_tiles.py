import unittest

from .flash_tiles_check import check_launch,check_schedule
from .flash_tiles_design import ARM,PHASES,count,sequence,verify
from .flash_tiles_report import combine,edges,effects,single,subtract


class TileTest(unittest.TestCase):
    def test_grid(self):
        g=verify()
        self.assertEqual(len(g),238)
        self.assertEqual({v["index"] for v in sequence(1)},set(range(238)))
        self.assertNotEqual(sequence(0),sequence(1))
        for q in g:
            self.assertGreaterEqual(q["capacity"],q["total"])
            self.assertEqual(q["ctas"],q["h"]*((q["q"]+127)//128))
        self.assertEqual(count(64,0,True,64),(0,1))
        self.assertEqual(count(65,0,True,64),(0,2))
        self.assertEqual(count(65,0,True,128),(0,1))
        self.assertEqual(count(128,64,True,128),(0,2))
        self.assertEqual(count(128,64,True,64),(1,2))
        self.assertEqual(count(129,0,False,128),(2,2))
        self.assertEqual(count(129,0,True,128),(1,3))
        self.assertEqual(count(129,0,True,64),(2,4))

    def test_metadata(self):
        q=verify()[0]
        v=dict(BLOCK_M=128,BLOCK_N=64,num_warps=8,num_stages=3,smem=8192,
               cubin="1"*64,spills=0,regs=64,shared_kv=False,causal=1)
        t=dict(kind=0,kernel="_flash_prefill_fwd_kernel",status=0,grid=[1,8,1],
               block=[256,1,1],shared=8192)
        self.assertEqual(check_launch(q,"narrow",v,[t])["threads"],256)
        for k in set(ARM)-{"narrow"}:
            with self.assertRaises(AssertionError):
                check_launch(q,k,v,[t])
        for u in (dict(t,block=[128,1,1]),dict(t,grid=[2,8,1]),dict(t,shared=4096)):
            with self.assertRaises(AssertionError):
                check_launch(q,"narrow",v,[u])

    def test_bounds(self):
        self.assertEqual(single(range(1,32)),(16,4,28))
        self.assertEqual(subtract((5,4,8),(3,1,6)),(2,-2,7))
        plan=verify()
        self.assertEqual(len(list(edges(plan,[{}]*3))),1300)
        subset=[t for t in plan if t["q"] in (64,65) and t["stage"]=="causal" and t["family"]=="source"]
        self.assertEqual(len(subset),2)
        measures,records,times,valid={},[],[],{}
        for q in subset:
            i=q["index"]
            s={k:[10. if q["q"]==64 or k=="new" else 15.]*31 for k in ARM}
            measures[i,"single"]=s
            valid.update({(i,k):1 for k in ARM})
        for r in range(3):
            u,v=effects(r,measures,valid)
            records.extend(u)
            times.append(v)
        comparisons=[x for x in combine(records,plan) if x["start"]=="old" and x["end"]=="new"]
        self.assertEqual([t["repeat_gain"] for t in comparisons],[0,1])
        item,=[z for z in edges(subset,times) if z["start"]=="old" and z["end"]=="new" and z["valid"]]
        self.assertEqual(item["direction"],"above")
        self.assertEqual(item["excess"],5.)

    def test_schedule(self):
        z=dict(kind="time",phase="series",inner=PHASES["series"],prep="repeat",wall_s=.5,
               order=[list(ARM) for _ in range(31)],samples={k:[1.]*31 for k in ARM})
        check_schedule(z,"series")
        z["order"][1].pop()
        with self.assertRaises(AssertionError):
            check_schedule(z,"series")
