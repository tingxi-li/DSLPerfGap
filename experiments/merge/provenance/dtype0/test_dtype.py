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
