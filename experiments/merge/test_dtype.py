"""CPU-only verification of cache precision thresholds."""
import unittest

from .dtype_report import confirm


class MixedDtypeTests(unittest.TestCase):
    def test_strict(self):
        s=dict(cache="44,38",heads=8,query="1,2",phase="combined",
               baseline="old",arm="new",valid=1,harm20=1,gain10=0)
        checks=[dict(run=i,totals=[44,38],heads=8,lengths=[1,2],phase="combined",
                     arm=a,passed=True,parent_exact=True,reference={"rel_l2":.002})
                for i in range(3) for a in ("old","new")]
        result,=confirm("float16",[s],checks)
        self.assertEqual(result["harm2"],1)
        checks[0]["reference"]["rel_l2"]=.0021
        result,=confirm("float16",[s],checks)
        self.assertEqual(result["valid2"],0)
        self.assertEqual(result["harm20"],1)
        self.assertEqual(result["harm2"],0)
        with self.assertRaises(AssertionError):
            list(confirm("float16",[s],checks[1:]))

    def test_inputs(self):
        from .dtype_report import projection
        terms="query key_cache value_cache key_cache_paged value_cache_paged key value".split()
        items=[dict(kind="projection",draw=i,
                    counts={k:dict(elements=3,changed=1,maximum=2**-25) for k in terms}) for i in range(2)]
        counts=list(projection(items,2))
        self.assertEqual(sum(t["primary"] for t in counts),6)
        items[1]["counts"]["key_cache_paged"]["changed"]=2
        with self.assertRaises(AssertionError):
            list(projection(items,2))
