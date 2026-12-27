"""Independent readers stay usable without CUDA or an installed study checkout."""
from itertools import product
from unittest import TestCase

from . import check_grid as grid
from . import check_trajectory as curve


class CrossedChecks(TestCase):
    def test_total(self):
        d,p,original=grid.plans()
        self.assertEqual(len(p),10)
        self.assertEqual(sum(z[-1] for z in d.values()),8)
        self.assertEqual(sum(len(c-original[k]) for k,c in p.items()),43)
        self.assertEqual(grid.ranks(),(11,5))

    def test_cube(self):
        cube={grid.packed({"a":a,"b":[b,c],"d":d}) for a,b,c,d in product(range(2),repeat=4)}
        edges,faces=grid.geometry(cube)
        self.assertEqual((len(edges),len(faces)),(32,24))
        # Removing one vertex also removes four incident edges and six faces.
        cube.pop()
        edges,faces=grid.geometry(cube)
        self.assertEqual((len(edges),len(faces)),(28,18))

    def test_compound(self):
        left={"a":3,"b":[1,2]}
        right={"a":4,"b":[9]}
        self.assertEqual(grid.differences(left,right),(1,2))
        verts={grid.packed(t) for t in grid.cross(left,right)}
        edges,faces=grid.geometry(verts)
        self.assertEqual((len(verts),len(edges),len(faces)),(4,2,0))

    def test_interaction(self):
        x=[(1.,1.)]*3
        y=[(2.,2.)]*3
        z=[(4.,4.)]*3
        self.assertEqual(grid.face(x,y,y,z),(False,False))
        self.assertEqual(grid.face(x,x,x,z),(True,False))
        self.assertEqual(grid.face(x,y,y,x),(True,True))
        self.assertEqual(grid.face(x,y,y,x[:2]+[(.5,8.)]),(False,False))

    def test_labels(self):
        self.assertEqual(grid.label([]),"invalid")
        self.assertEqual(grid.label([(.7,.8)]),"gain")
        self.assertEqual(grid.label([(.7,.8),(.95,1.2)]),"within")
        self.assertEqual(grid.label([(1.2,2.)]),"open")
        self.assertEqual(grid.label([(1.201,2.)]),"loss")

    def test_matched(self):
        t=dict(prep="evict",inner=1,order=[("old","new","aa")]*31,
               samples=dict(old=[2]*31,new=[5]*31,aa=[1]*31))
        self.assertEqual(grid.samples(t),[[2.5]*31,[5.]*31])
        t["order"][4]=["old","new","new"]
        with self.assertRaises(AssertionError):
            grid.samples(t)


class TrajectoryChecks(TestCase):
    def test_reconstruction(self):
        for n in (49,51,53):
            names=list(range(n))
            plans=curve.deploy(names,"graph")
            self.assertEqual(len(plans),n+14)
            for j in range(1,n+1):
                arm=plans["git_"+curve.prefix(j,n)]
                self.assertEqual(list(arm.values()),["git_new"]*j+["git_old"]*(n-j))
            self.assertEqual(len(curve.deploy(names,"eager")),11)

    def test_bounds(self):
        self.assertEqual(curve.bound(list(range(1,12))),(2,10))
        self.assertEqual(curve.bound(list(range(1,23)),412*2),(2,21))
        self.assertEqual(curve.label([(-1.,1.)],True,True),"bounded")
        self.assertEqual(curve.label([(-2.,-1.)],True,True),"unresolved")
        self.assertEqual(curve.label([(-2.,-1.01)],True,True),"gain")
        self.assertEqual(curve.label([(1.01,2.)],True,False),"unstable")

    def test_gates(self):
        data={(r,i):(True,.9,2.,1.1) for r,i in product(range(3),range(11))}
        r=curve.result(data,{"curve":412,"joint":64})
        self.assertEqual(r["curve"],"loss")
        self.assertEqual(r["classification"],"loss")
        for i in range(11):
            data[0,i]=(True,4.,-20.,-15.)
        self.assertEqual(curve.result(data,{})["classification"],"loss")
        data[0,3]=(False,4.,-20.,-15.)
        self.assertEqual(curve.result(data,{})["classification"],"invalid")
        for i in range(11):
            data[0,i]=(True,.1,1.1,1.1)
            data[2,i]=(True,.1,1.1,-1.5)
        self.assertEqual(curve.result(data,{})["classification"],"unresolved")

    def test_replay(self):
        test=dict(finite=True,strict=True,rel_l2=0.,same_top1=1,predictions=1,passed=True)
        clean={"tests":{"parent":test,"direct":test},"output":"a"*64}
        marks={("git_first",k):dict(clean,when=k) for k in ("before","after")}
        self.assertTrue(curve.usable(marks,"git_first",1,"graph"))
        marks["git_first","after"]["output"]="b"*64
        self.assertFalse(curve.usable(marks,"git_first",1,"graph"))
        self.assertTrue(curve.usable(marks,"git_first",1,"eager"))
        test["same_top1"]=0
        with self.assertRaises(AssertionError):
            curve.passed(test,1)
