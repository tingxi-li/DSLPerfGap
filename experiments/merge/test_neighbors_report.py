"""Independent offline checks on synthetic inputs, including exact gate ties."""
from itertools import permutations
from statistics import mean
from unittest import TestCase

from .neighbors_report import effects, linked, pair, panel_score, ticks, launches
from .neighbors_budget import (exact, timed, trace, stop, ensure, poisson_binomial, MEASURES)


def toy(i,y=12,aa=10,screen=None,fail=-1):
    q=dict(pr=46170,index=i,frame="K",overlap="new" if i else "public",prior_index=0 if not i else "")
    trials=[]
    for run in range(3):
        outcome=screen if screen is not None and run==0 else y
        t=dict(run=run,phase="graph",primary=1,cost=1.,valid=int(run!=fail),aa_ok=int(aa==10),
               control_ratio=aa/10)
        for side,m in [("old",10),("aa",aa)]:
            stats=pair(ticks([m]*31),ticks([outcome]*31))
            t.update({side+"_"+k:v for k,v in stats.items()})
            for label in ("names","block","grid"):
                t[side+"_"+label]="constant"
        t.update(new_names="kernel",new_block="",new_grid=str(i))
        trials.append(t)
    return effects(q,trials,{(46170,0):1.10})


class NeighborsRead(TestCase):
    def test_duplicate_is_not_treatment(self):
        t=toy(1,15,aa=10)
        for r in range(3):
            self.assertEqual((t[f"aa{r}"],t[f"ratio{r}"]),(1.,1.5))

    def test_interval(self):
        s=pair(ticks([1]*31),ticks(list(range(31,0,-1))))
        self.assertEqual([s[k] for k in ("low","lo","ratio","hi","high")],[3,11,16,21,29])
        self.assertEqual([s[k] for k in ("dlow","dlo","delta","dhi","dhigh")],[2,10,15,20,28])
        self.assertRaises(AssertionError,ticks,[float("nan")]*31)
        self.assertRaises(AssertionError,ticks,[0]*31)

    def test_retained_ties(self):
        valid=dict(valid=1,old_num=10,old_den=11,aa_num=1,aa_den=1)
        self.assertEqual(panel_score([valid])["old_pass"],1)
        self.assertEqual(panel_score([valid])["aa_pass"],0)
        large=dict(valid,old_num=120,old_den=100)
        quick=dict(valid,old_num=1,old_den=3)
        self.assertTrue(panel_score([large,quick])["old_pass"])
        self.assertFalse(panel_score([dict(large,old_num=121),quick])["old_pass"])
        self.assertEqual(panel_score([dict(valid,valid=0)]),{})
        loss=toy(1)
        self.assertFalse(loss["alarm"] or loss["loss"] or loss["plus2"])

    def test_checks(self):
        unstable=toy(1,15,aa=13)
        self.assertTrue(unstable["valid"] and unstable["alarm"])
        self.assertFalse(unstable["stable"] or unstable["loss"])
        invalid=toy(1,15,fail=1)
        self.assertEqual(invalid["status"],"invalid")
        self.assertTrue(invalid["alarm"])
        self.assertFalse(invalid["loss"] or invalid["located"])
        invalid0=toy(1,15,fail=0)
        self.assertFalse(invalid0["alarm"] or invalid0["loss"])
        borderline=toy(1,12,screen=13)
        self.assertTrue(borderline["alarm"] and not borderline["loss"])

    def test_unique_edges_require_same_anchor(self):
        action=dict(index=0,original=0,axis="m",base=64,target=1,value=65,status="test")
        ops=[dict(action,action=k) for k in ("plus","power_up")]
        src=toy(0,8)
        dst=toy(1,13,screen=11)
        link,=list(linked([src,dst],ops))
        self.assertTrue(link["unit"] and link["boundary"] and link["joint_reversal2"])
        self.assertEqual(link["new_names_changed"],0)
        self.assertEqual(link["new_grid_changed"],1)
        self.assertEqual(link["new_block_changed"],"")
        self.assertFalse(link["located"])
        link,=list(linked([dict(src,printed_fast=0),dst],ops))
        self.assertFalse(link["reversal"] or link["joint_reversal"])
        self.assertTrue(link["local_reversal"])
        link,=list(linked([toy(0,10),dst],ops))
        self.assertFalse(link["local_reversal"] or link["reversal"])

    def test_launch_multiset(self):
        node=dict(kind=0,kernel="f",grid=[5,2,1],block=[256,1,1],shared=0,status=0)
        a=[node,dict(kind=1)]
        b=[dict(kind=1),dict(node,grid=[6,2,1])]
        self.assertEqual(launches(a,3),launches(b,3))
        self.assertNotEqual(launches(a,4),launches(b,4))
        self.assertEqual(launches(a,4),launches(a[::-1],4))
        self.assertNotEqual(launches(a,1),launches(a+[node],1))


class StopRule(TestCase):
    def test_nonuniform_cost(self):
        for vals in [
            [(1,0,.9),(1,1,.1),(0,1,3.),(0,0,.2),(0,0,4.)],
            [(0,1,4.),(0,0,2.)],[(1,0,2.),(1,0,5.)],[(1,1,.7)],[(0,0,2.)],
        ]:
            harm=int(any(x[1] for x in vals))
            for k in range(1,len(vals)+2):
                exact_row=exact(vals,k)
                ensure(exact_row,harm,len(vals))
                choices=[]
                for order in permutations(range(len(vals))):
                    choices.append(stop(trace(order,vals,100.),harm,"count",k))
                for m in MEASURES:
                    self.assertAlmostEqual(exact_row[m],mean(x[m] for x in choices))

    def test_partial_and_full_time(self):
        values=[(0,0,.25),(1,1,.5),(1,0,.25)]
        prefix=trace(range(3),values,100)
        on=stop(prefix,1,"seconds",.75)
        self.assertEqual((on["located"],on["tests"],on["over"]),(1,2,0))
        short=stop(prefix,1,"seconds",.5)
        self.assertEqual((short["alarm"],short["seconds"],short["over_seconds"]),(0,.75,.25))
        one=stop(prefix,1,"seconds",.25)
        self.assertEqual((one["miss"],one["tests"],one["over"]),(1,1,0))
        short=stop(prefix,1,"seconds",.125)
        self.assertEqual((short["tests"],short["seconds"],short["over"]),(1,.25,1))
        wrong=stop(trace([2,1,0],values,100),1,"seconds",2.)
        self.assertEqual((wrong["hit"],wrong["unconfirmed"],wrong["located"]),(1,1,0))

    def test_coupled(self):
        values={9:(0,0,.25),1:(1,1,.25),4:(1,0,.25),6:(0,1,.25)}
        bounds=[.125,.25,.5,1.,2.]
        got=timed(values,40941,bounds,trials=8192)
        self.assertEqual(got[1.],got[2.])
        self.assertEqual(got[.125]["over"],1)
        self.assertEqual(got[.125]["located"],0.)
        self.assertEqual(got[1.]["hit"],1.)
        for a,b in zip(bounds,bounds[1:]):
            self.assertLessEqual(got[a]["located"],got[b]["located"])
        for k in range(1,3):
            count=exact(list(values.values()),k)
            self.assertAlmostEqual(got[k/4]["located"],count["located"],delta=.025)

    def test_panel_range(self):
        self.assertEqual(poisson_binomial([0.,1.,.5,0.,1.]),(2,3))
        self.assertEqual(poisson_binomial([.99,.99]),(2,2))
        self.assertEqual(poisson_binomial([.025]),(0,0))
        self.assertEqual(poisson_binomial([.5]*8),(1,7))


class SeparateReader(TestCase):
    def test_regenerate(self):
        from .check_neighbors import check_ranks,frame
        check_ranks()
        grid,originals,links=frame()
        self.assertEqual((len(grid),len(originals),len(links)),(17,171,2422))

    def test_reorder(self):
        from .check_neighbors import permutation_time,permutation_count
        seq=[(0,0,.14),(0,1,.27),(1,0,.12),(1,1,.03),(0,0,1.01)]
        indices=dict(enumerate(seq))
        sampler=timed(indices,46170)
        fields=("alarm","located","tests","seconds","over","over_seconds")
        for k,v in permutation_time(seq,46170).items():
            for name,value in zip(fields,v,strict=True):
                self.assertAlmostEqual(sampler[k][name],value)
        for k in (1,2,3,5):
            for name,value in zip(fields,permutation_count(seq,k),strict=True):
                self.assertAlmostEqual(exact(seq,k)[name],value)
