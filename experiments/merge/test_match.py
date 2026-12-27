"""A tuple/list of arguments does not imply one scalar change."""
import unittest

from .match import match, compare, adjacent, priority, K, N


class Match(unittest.TestCase):
    def test_cardinalities(self):
        def rows(x,y):
            return match("cohort",111,dict(seq_lens=x),dict(seq_lens=y))
        self.assertEqual(rows([[1,32],[2,112]],[[1,32],[1,112]])["coordinate"],"seq_lens[1][0]")
        self.assertEqual(rows([[1,32]],[[1,32],[2,112]])["single"],0)
        self.assertEqual(rows([[1,32]],[[2,33]])["single"],0)
        self.assertEqual(rows([[1,32]],[[1,32]])["changes"],0)
        self.assertEqual((K,N),(4,1483))

    def test_controls(self):
        for x,y in [(8,7),(8192,8193)]:
            self.assertTrue(adjacent(x,y))
        for x,y in [(5,4),(31,33),(4095,4094),(8.,9)]:
            self.assertFalse(adjacent(x,y))
        self.assertEqual(match("history",1046,dict(pattern="minor"),dict(pattern="random"))["dimension"],"setting")
        self.assertEqual(match("history",1046,dict(pattern="one"),dict(pattern="random"))["dimension"],"distribution")
        self.assertEqual(match("native",25775,dict(k=1),dict(k=2))["dimension"],"setting")
        self.assertEqual(match("cohort",106,dict(k=128),dict(k=1024))["dimension"],"geometry")
        a={"x":"1","y":"2","a":0,"b":1}
        b={"x":"8","y":"9","a":1,"b":3}
        self.assertLess(priority(a,"single"),priority(b,"single"))
        self.assertGreater(priority(a,"geometry"),priority(b,"geometry"))

    def test_same_orientation(self):
        def cell(x,y):
            return {f"{name}{r}":v for r,ratio in enumerate([x,y],1) for name,v in
                    (("ratio",ratio),("low",ratio-.02),("high",ratio+.02),("lo",ratio-.01),
                     ("hi",ratio+.01),("delta",100*(ratio-1)))}
        # Larger ratio switches cells. No ordered contrast.
        flip=compare(cell(.5,1.4),cell(1.4,.5))
        self.assertEqual((flip["sensitive"],flip["higher"]),(0,""))
        a=compare(cell(.5,.5),cell(.7,.7))
        self.assertEqual((a["both_stable_gain"],a["stable_reversal"]),(1,0))
        b=compare(cell(.85,.82),cell(1.32,1.33))
        self.assertEqual((b["both_gain"],b["stable_reversal"]),(0,1))
        c=compare(cell(.85,.82),cell(1.215,1.215))
        self.assertEqual((c["reversal"],c["stable_reversal"]),(1,0))


if __name__=="__main__":
    unittest.main()
