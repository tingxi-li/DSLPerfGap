"""Counterfactuals should reject launch drift and keep choices outcome-blind."""
from collections import Counter
from unittest import TestCase

from .bias_design import assignments,check,indices,models,priorities,sites
from .bias_full_report import classify
from .bias_local_report import chance
from .bias_nodes import check_assignments,group,local_checks
from .geometry_check import verify_nodes
from .geometry_design import EIGHT,verify
from .properties_report import family,reduce_time


def node(g,kind="GatherGPUKernelLi4E",block=256):
    return [dict(grid=[g,1,1],block=[block,1,1],shared=0,kernel=kind,status=0,kind=0)]


def launches():
    base=node(99,"GatherCUDAKernel")
    return dict(old=base,aa=base,new=node(8),twin=node(8),grid=node(32),plan=node(16,block=512),
                scalar=node(8,"GatherGPUKernelLi1E"),both=node(99,"GatherGPUKernelLi1E"),
                previous=node(99),unit=node(128,"GatherGPUKernelLi1E"))


class FrameworkControls(TestCase):
    def test_paired_frames(self):
        samples=verify()
        self.assertEqual(len(samples),726)
        common=[x for x in samples if x["panel"]=="common"]
        self.assertEqual(len(common),678)
        counts=Counter((t["t"],t["k"],t["inner"],t["dist"]) for t in common)
        self.assertEqual(set(counts.values()),{3})
        self.assertEqual(len({t["size"] for t in common if t["fixed"]}),1)

    def test_geometry(self):
        c=dict(pr=72225,mode=1,size=32768,vec=4)
        a=launches()
        b={k:a[k]*8 for k in EIGHT}
        self.assertEqual(verify_nodes(c,a,b)["grid"][0],32)
        for key,wrong in [("grid",node(31)),("plan",node(16)),("scalar",node(8)),
                          ("both",node(99)),("aa",node(98,"GatherCUDAKernel"))]:
            z=dict(a,**{key:wrong})
            with self.subTest(key=key),self.assertRaises(AssertionError):
                verify_nodes(c,z,{k:z[k]*8 for k in EIGHT})
        with self.assertRaises(AssertionError):
            verify_nodes(c,a,dict(b,twin=a["twin"]*7))

    def test_held_out_images_and_local_screen(self):
        check()
        self.assertFalse({j for bag in indices(1) for j in bag}&{j for bag in indices(2) for j in bag})
        self.assertAlmostEqual(chance(5,2,2),.7)
        self.assertEqual(chance(3,1,7),1.)
        for key in models():
            calls=sites(key)
            ranks=priorities(calls)
            groups=set(ranks["first"])
            for order in ranks.values():
                self.assertEqual(len(order),len(groups))
                self.assertEqual(set(order),groups)
            ratios={j:1.20001 for j in groups}
            flags=assignments(calls,ratios)
            self.assertEqual(flags["aa"],flags["old"])
            self.assertEqual(flags["first"].count("new"),1)
            self.assertEqual(flags["screen"],flags["old"])
            self.assertEqual(flags["frequent"].count("old"),
                             sum(calls[j]["frequency"] for j in ranks["frequent"][:2]))
            on_cut=assignments(calls,{j:1.20 for j in groups})
            self.assertEqual(on_cut["screen"],flags["new"])
            self.assertEqual(on_cut["positive"],flags["old"])

    def test_nontarget_invariance(self):
        calls={a:v for a,v in launches().items() if a in ("old","aa","new","grid")}
        local_checks(dict(axis=0,inner=8,size=32768),dict(cold=calls,eight={a:v*8 for a,v in calls.items()}))
        plans={a:[a] for a in calls}
        bag={a:group(v+node(4,"mm")) for a,v in calls.items()}
        check_assignments(plans,bag,[calls])
        with self.assertRaises(AssertionError):
            check_assignments(plans,dict(bag,new=group(calls["new"]+node(5,"mm"))),[calls])
        with self.assertRaises(AssertionError):
            check_assignments(plans,dict(bag,new=bag["grid"]),[calls])

    def test_equivalence(self):
        for lo,hi,stable,label in [(-.01,.009,1,"unresolved"),(-.009,.009,1,"bounded"),
                                   (.02,.03,1,"loss"),(-.03,-.02,1,"gain"),(.02,.03,0,"unstable")]:
            self.assertEqual(classify(lo,hi,stable,.01),label)

    def test_query(self):
        self.assertEqual([family(*a) for a in ((0,0),(1,1),(0,1),(2,1))],["none","same","more","fewer"])
        v={m+"_"+a:[n]*31 for m in ("copy","lookup") for a in ("old","aa","new")
           for n in [4096 if m=="lookup" and a=="new" else 8]}
        t=dict(phase="direct",prep="evict",inner=1,samples=v,order=[list(v)]*31,wall_s=1.)
        r={q["phase"]:q for q in reduce_time(dict(setup_s=.5),t)}
        self.assertEqual(r["copy"]["new_query_delta"],4088)
        self.assertEqual(r["lookup"]["ratio"],512)
        self.assertEqual(r["copy"]["ratio"],1)
        t["order"][-1]=list(v)[1:]
        with self.assertRaises(AssertionError):
            list(reduce_time(dict(setup_s=.5),t))
