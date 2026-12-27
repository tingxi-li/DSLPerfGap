"""Offline invariants for the address interventions, scheduling and measurements."""
import unittest

from .flat_assets import MODELS,indices
from .flat_catalog_report import offsets
from .flat_design import all_sites,arms,assignment,info,layouts,order,requests,take_flat
from .flat_policy import priority
from .flat_results import contrast_quartiles,direction


class TestFlat(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(offsets([("table",507),("scale",96),("bias",96)]),
                         (dict(table=0,scale=507,bias=603),699))
        for key,n in zip(MODELS,(25,49,0,26,4,0),strict=True):
            self.assertEqual(int(info(key)["exposed"]),n)
            self.assertEqual(sum(int(z["exposed"]) for z in all_sites(key).values()),n)
            self.assertEqual(len(layouts(key)),4 if n else 2)

    def test_sources(self):
        self.assertEqual(sum(len(order(k,0)) for k in MODELS),80)
        batches=set()
        for r in range(3):
            for y,x in zip(indices(r,16),indices(r,1),strict=True):
                self.assertEqual(x,y[:1])
                self.assertEqual(len(y),16)
                self.assertFalse(set(y)&batches)
                batches.update(y)
            for k in MODELS:
                cases=order(k,r)
                self.assertEqual(len(set(cases)),len(cases))
                for j in range(len(cases)):
                    self.assertEqual(sorted(requests(k,r,j)),list(range(7)))
        self.assertEqual(len(batches),336)

    def test_four_placements(self):
        for layout,v in zip(("native","packed","isolated","restored"),((0,0),(1,1),(0,1),(1,0)),strict=True):
            self.assertEqual(tuple(take_flat(layout,x) for x in (False,True)),v)
        actual=list(reversed(all_sites("swint")))
        for layout in layouts("swint"):
            a={n:assignment("swint",actual,layout,n) for n in arms("swint",layout)}
            self.assertEqual(a["old"],a["aa"])
            self.assertEqual(set(a["new"].values()),{"new"})
            if "first" in a:
                self.assertEqual([k for k,z in a["first"].items() if z=="new"],actual[:1])
                self.assertEqual([k for k,z in a["half"].items() if z=="new"],actual[:14])
            if "offset" in a:
                self.assertEqual(sum(v=="new" for v in a["offset"].values()),25)
                self.assertTrue(all(a["offset"][k]!=a["aligned"][k] for k in actual))

    def test_intervals(self):
        def samples(delta):
            return [dict(run=r,request=j,delta=j*20+r+delta) for r in range(3) for j in range(7)]
        for z in contrast_quartiles(samples(20),list(reversed(samples(24)))):
            self.assertEqual((z["lo"],z["median"],z["hi"]),(-4,-4,-4))
        self.assertEqual(direction(False,True,1.2,1.3),"ineligible")
        self.assertEqual(direction(True,True,.99,1.01),"inside")
        self.assertEqual(direction(True,False,.90,.95),"unstable")

    def test_policy(self):
        vals=[dict(first=j,size=n,frequency=f,path=p) for j,(n,f,p) in
              enumerate([(20,1,"vector"),(5,5,"vector"),(80,2,"vector"),(10,3,"two")])]
        result=priority(vals)
        self.assertEqual({k:v[0] for k,v in result.items()},
                         dict(earliest=0,minimum=1,maximum=2,extremes=1,frequent=1,volume=2,changed=3))
        self.assertEqual(result["extremes"],[1,2,3,0])
        self.assertTrue(all(sorted(q)==list(range(4)) for q in result.values()))
