"""Counterexamples and invariants of the held-input analysis."""
import unittest

from .retention import (PASS, LIMIT, FAMILY, RANK, block_limits, classify, cuts,
                        profile, screening, status)


def trial(i,a,b,c=None):
    t=dict(index=str(i),op="op",frame="I")
    for r,w in enumerate((a,b),1):
        t.update({k+str(r):value for k,value in zip(("lo","hi","low","high"),(*w,*w))})
        alt=c if c else w
        t.update({"aa_"+k+str(r):v for k,v in zip(("low","high"),alt)})
    return t


def sketch(items,method="joint"):
    return profile(list(classify(items,method)),method)


class Retention(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(status(PASS,PASS,PASS),"supported")
        self.assertEqual(status(1,LIMIT,LIMIT),"supported")
        self.assertEqual(status(LIMIT,1.3,LIMIT),"undecided")
        self.assertEqual(status(1.20001,1.3,LIMIT),"contradicted")
        with self.assertRaises(AssertionError):
            status(3,2,LIMIT)

    def test_repeated(self):
        fast=(.39,.50)
        slow=(1.25,1.27)
        conflict=sketch([trial(7,fast,slow),trial(8,slow,fast)])
        self.assertEqual(conflict["ceiling"],"undecided")
        self.assertEqual(conflict["ceiling_contradicted"],0)
        both=sketch([trial(7,fast,fast),trial(8,slow,slow)])
        self.assertEqual((both["gain_and_loss"],both["coexist"]),(1,1))
        self.assertEqual(both["ceiling"],"contradicted")
        self.assertEqual(both["gate"],"contradicted")
        lower=(1.21,1.22)
        wider=(1.06,1.25)
        two=sketch([trial(12,lower,lower),trial(9,wider,wider),trial(3,wider,wider)])
        self.assertEqual((two["index_L"],two["index_U"]),("12","3"))
        self.assertEqual((two["L"],two["U"]),(1.21,1.25))

    def test_second_parent(self):
        slow=(1.26,1.27)
        items=[trial(1,slow,slow,(1.18,1.19))]
        self.assertEqual(sketch(items)["ceiling"],"contradicted")
        self.assertEqual(sketch(items,"both")["ceiling"],"undecided")
        self.assertEqual(sketch(items,"both")["parent"],"contradicted")
        t=trial(2,(.86,.88),(.85,.89),(.9,.93))
        self.assertEqual(sketch([t],"ordinary")["gate"],"supported")
        self.assertEqual(sketch([t],"both")["gate"],"undecided")
        self.assertEqual(sketch([t],"both")["parent"],"supported")

    def test_rank_bounds(self):
        self.assertEqual((FAMILY,RANK),(12008,4))
        record=dict(samples=dict(old=[2]*31,new=list(range(1,32)),aa=[4]*31),
                    order=[["old","new","aa"]]*31)
        t=block_limits(record,"old")
        self.assertEqual((t["low"],t["high"]),(2,14))
        u=block_limits(record,"aa")
        self.assertEqual((u["low"],u["high"]),(1,7))
        record["order"][0]=["aa","aa","new"]
        with self.assertRaises(AssertionError):
            block_limits(record,"old")

    def test_aggregate(self):
        tests=[dict(ratio0=.2,old_us0=1,new_us0=.2,index=7),dict(ratio0=2.,old_us0=30,new_us0=60,index=9)]
        v=screening(tests)
        self.assertEqual((v["mean"],v["mean_guard"],v["maximum"],v["sum"],v["every"]),(1,0,0,0,0))
        self.assertEqual(v["first"],9)
        modified=[dict(x,old_us0=100,new_us0=100*x["ratio0"]) if x["index"]==7 else x for x in tests]
        self.assertEqual(screening(modified)["sum"],1)
        self.assertEqual(screening(modified)["mean0"],v["mean0"])
        self.assertEqual(screening(tests[::-1]),v)
        checks=[dict(ratio0=x,old_us0=1,new_us0=x,index=i) for i,x in enumerate([.4,1.2])]
        self.assertEqual(screening(checks)["mean_guard"],1)
        self.assertEqual(screening(checks)["every"],0)

    def test_scope(self):
        entries=[dict(frame=f,public=int(f=="J"),repeated=1) for f in ("A","J","B")]
        split=cuts(entries)
        self.assertEqual([len(split[k]) for k in ("inventory","earlier","later","public","repeated")],[3,2,1,1,3])


if __name__=="__main__":
    unittest.main()
