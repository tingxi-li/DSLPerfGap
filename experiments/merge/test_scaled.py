import unittest
import numpy as np

from .scaled_build import adjust,COUNT
from .scaled_design import design,ends,FAMILY,RNG,SIZES,draws
from .scaled_report import simultaneous,joint,lengths


class TestScaling(unittest.TestCase):
    def test_template(self):
        generator="GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)))"
        with self.assertRaises(AssertionError):
            adjust("other")
        with self.assertRaises(AssertionError):
            adjust(generator+generator)
        code=adjust("x="+generator+";")
        self.assertIn(generator,code)
        self.assertIn("std::size_t{1048576}",code)

    def test_design(self):
        rows=list(design("tests"))
        self.assertEqual(len(rows),108)
        self.assertEqual({x["source"] for x in rows},{"original","million","prefix"})
        bounded=list(design("bounded"))
        total=sum(len(ends(x["last"],x["k"])) for x in bounded)
        self.assertEqual(total,140)
        self.assertEqual(FAMILY,(108*2+total)*16)
        bounds=simultaneous(range(31))
        self.assertEqual(bounds,{"rank":4,"strict_lo":3,"strict_hi":27})

    def test_order(self):
        self.assertEqual(len(set(RNG)),3)
        self.assertEqual(max(SIZES),COUNT)
        for b,k in ((5,8),(8,16),(5,32),(8,32)):
            end=ends(b,k)
            seed=draws(0,b)
            np.testing.assert_array_equal(seed,draws(0,b))
            x=seed[:1024]
            assert np.unique(x).size<len(x)
            for z in end:
                bits=(x.astype(np.int64)+2**(k-1))&((1<<z)-1)
                np.testing.assert_array_equal(np.argsort(bits,kind="stable"),np.argsort(x,kind="stable"))

    def test_envelope(self):
        outcomes=[]
        for i,src in enumerate(("original","prefix","million")):
            for a in ("new","merge"):
                r=1 if i<2 else 1.4
                error=.05 if a=="new" else .1
                outcomes.append(dict(arm=a,panel="tests",index=i*36,phase="direct",range="window",
                    end=0,source=src,k=8,v=0,o=64,first=0,last=0,descending=False,
                    n0=1,n1=2,n2=3,ratio=r,lower=r,upper=r,strict_lo=r-error,strict_hi=r+error,
                    floor=3,aa=0,valid=1,stable=1,harmed=int(i==2),gain=0,adjusted=0,adjusted_gain=0,
                    harm2=0,alarm=0))
        rows=list(lengths(joint(outcomes)))
        self.assertEqual(len(rows),2)
        for row in rows:
            self.assertEqual(row["positive"],1)
            self.assertAlmostEqual(row["effect_hi"],1.5/.9)
            self.assertAlmostEqual(row["effect_lo"],1.3/1.1)
