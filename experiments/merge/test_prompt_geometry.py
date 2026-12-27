"""Unit tests independent of attention software or compiler."""
import unittest

from .prompt_geometry_design import (ARMS,BLOCKS,CELLS,JOBS,WIDTHS,cases,label,plan,specialize)
from .prompt_geometry_report import (consistent,interactions,measures,paired,summarize)


class FullPrefillTest(unittest.TestCase):
    def test_semantic_map(self):
        self.assertEqual(len(CELLS),16)
        self.assertEqual(len(set(label(d,a) for d,a in JOBS)),24)
        for _,h,r in CELLS:
            q,k=plan(h,r)
            self.assertEqual(q,[i//(h//16) for i in range(h)])
            self.assertEqual([k[j//r] for j in range(h)],[j//8 for j in q])
        self.assertNotEqual(cases(0),cases(1))

    def test_timing_order(self):
        from random import Random
        from .prompt_geometry_check import samples,shuffled,TAGS
        captured=list(reversed(TAGS))
        g=Random(76)
        row=dict(phase="whole",inner=1,prep="evict",wall_s=1,samples={x:[5.]*BLOCKS for x in captured},
                 order=[shuffled(captured,g) for _ in range(BLOCKS)])
        self.assertEqual(set(samples(row,Random(76),captured)),set(JOBS))
        with self.assertRaises(AssertionError):
            samples(row,Random(76),TAGS)
        row["order"][0].reverse()
        with self.assertRaises(AssertionError):
            samples(row,Random(76),captured)

    def test_two_grids(self):
        from .prompt_geometry_check import spec
        for n,h,r in CELLS:
            m=dict(cubin="f"*64,regs=64,registers=64,shared=0,ldl=0,stl=0,
                   spills=0,stack=0,warps=4,instructions=10)
            a=dict(m,kernel="_fwd_kernel",grid=[1,h,n//128],BLOCK_M=128,BLOCK_N=64,num_unroll_cache=4)
            b=dict(m,kernel="kernel_paged_attention_2d",grid=[1,h//r])
            y=dict(m,kernel="kernel_unified_attention_2d",grid=[n//(16//r)+1,h//r],BLOCK_Q=16//r)
            spec([a,b],"old",n,h,r)
            spec([y],"new",n,h,r)
            if r!=1:
                with self.assertRaises(AssertionError):
                    spec([a,dict(b,grid=[1,h])],"old",n,h,r)

    def test_edit(self):
        text="stride_k_cache_3: tl.int64, stride_v_cache_3: tl.int64"
        self.assertEqual(specialize(text,"both"),text.replace("int64","constexpr"))
        self.assertEqual(specialize(text,"value").count("constexpr"),1)
        with self.assertRaises(AssertionError):
            specialize(text+text,"key")

    def test_ratio_and_time(self):
        runs=[]
        z=[]
        for i in range(3):
            obs=dict(case=0,run=i,heads=16,kv=2,length=2048,ratio=8)
            raw={(d,a):[4.]*BLOCKS for d,a in JOBS}
            for a in ("new","bb"):
                raw[64,a]=[16.]*BLOCKS
                raw[128,a]=[12.]*BLOCKS
            for a in ("old","aa"):
                raw[128,a]=[10.]*BLOCKS
            runs.extend(measures(obs,raw))
            z.extend(interactions(obs,raw))
        ok={0:consistent(runs)}
        out=list(summarize(runs,ok,"ratio"))
        change=list(summarize(z,ok,"interaction"))
        t,=list(paired(out,change))
        self.assertTrue(t["stable"])
        self.assertAlmostEqual(t["relative"],.3)
        self.assertEqual(t["absolute_us"],-10)
        self.assertEqual((t["loss64"],t["loss128"]),(1,0))
        self.assertEqual(t["width_new"],.75)
        self.assertEqual(t["width_old"],2.5)
        u,=[v for v in change if v["contrast"]=="width"]
        self.assertEqual(u["alternatives"],16)


if __name__=="__main__":
    unittest.main()
