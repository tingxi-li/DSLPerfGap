"""Protocol checks for the historical deployment replication. No GPU dependencies."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from .design import read
from .gn_prefix_check import assess, checks, verify_time
from .gn_prefix_plan import (BLOCKS, FILE, N, ORIGINS, caption, deployments, fold, requests,
                             sites, validate)
from .gn_prefix_report import (BASES, COUNT, CURVE, direction, forecast, order, paired, paths,
                               pooled, shape, summarize, within)


def fixture(phase="graph", n=9):
    names = [str(i) for i in range(n)]
    samples = {}
    for a in deployments(names,phase):
        label = a.partition("_")[2]
        value = {"first":105., "all":85., "rest":80., "constants":103., "divisor":99.}.get(label,100.)
        if a=="release_first":
            value = 102.
        samples[a] = [value]*3
    return dict(model="resnet",size=224,batch=1,phase=phase,run=0,request=0,
                samples=samples,valid=dict.fromkeys(samples,True))


class PrefixTests(TestCase):
    def test_inputs(self):
        parts = requests()
        self.assertEqual(len(parts),32)
        self.assertEqual({fold(r) for r in range(3)},{11,12,13})
        self.assertRaises(AssertionError,fold,1,True)
        self.assertEqual(len({x for (k,r,s),z in parts.items() if k[0]!="unet" and not s
                              for q in z for x in q["sources"].split()}),528)
        rec = read(FILE)
        rec[1]["rows"] = rec[0]["rows"]
        rec[1]["content"] = rec[0]["content"]
        self.assertRaises(AssertionError,validate,rec)

    def test_order_and_count(self):
        for z in sites().values():
            names = [x["name"] for x in z]
            n = len(names)
            graph = deployments(names,"graph")
            eager = deployments(names,"eager")
            self.assertEqual(len(eager),11)
            self.assertEqual(len(graph),n+14)
            for k in range(1,n+1):
                arm = "git_"+caption(k,n)
                plan = graph[arm]
                self.assertEqual([s for s in plan if plan[s]=="git_new"],names[:k])
            for s in ORIGINS:
                for name in names:
                    self.assertNotEqual(graph[s+"_first"][name],graph[s+"_rest"][name])
                self.assertEqual(eager[s+"_aa"],eager[s+"_old"])
                self.assertEqual(eager[s+"_all"],graph[s+"_all"])
            self.assertEqual(graph["git_constants"][names[0]],"constants")
            self.assertEqual(graph["git_every"],dict.fromkeys(names,"constants"))

    def test_duplicate_arm(self):
        t = fixture()
        row = dict(samples=t["samples"], phase="graph", prep=None, inner=1,wall_s=2.,
                   order=[list(t["samples"])]*3)
        verify_time(row,list(t["samples"]),True)
        row["order"][0][0] = row["order"][0][1]
        self.assertRaises(AssertionError,verify_time,row,list(t["samples"]),True)

    def test_decisions(self):
        self.assertEqual(direction(-1,1),"bounded")
        self.assertEqual(direction(1,2),"unresolved")
        self.assertEqual(direction(1.01,1.05),"loss")
        self.assertEqual(direction(-2,-1.01),"gain")
        self.assertEqual(direction(-2,-1.01,stable=False),"unstable")
        self.assertEqual(direction(-2,-1.01,valid=False),"invalid")
        self.assertEqual(order(range(11)),(2,1,9))
        self.assertEqual(COUNT,64)
        self.assertEqual(CURVE,412)
        self.assertGreater(order(range(22),CURVE*2)[0],0)
        self.assertRaises(AssertionError,order,[1])

    def test_interval_guard(self):
        a = [dict(base=b,pct=t+int(b=="aa")) for b in BASES for t in range(22)]
        k,l,h = pooled(a,COUNT)
        self.assertEqual(l,k-1)
        self.assertEqual(h,23-k)
        self.assertRaises(AssertionError,pooled,a[:-1],COUNT)
        t = fixture()
        q = next(paired(t,"git","old"))
        values = [dict(q,request=i,aa_pct=1.) for i in range(N)]
        self.assertFalse(within(values)["stable"])
        self.assertRaises(AssertionError,within,[values[0]]*N)

    def test_conditional_effects(self):
        t = fixture()
        d = {v["effect"]:v for v in paired(t,"git","old")}
        self.assertEqual(d["interaction"]["pct"],0)
        self.assertEqual(d["first_given_rest"]["pct"],5)
        self.assertEqual(d["rest_given_first"]["pct"],-20)
        self.assertAlmostEqual(d["git_minus_release_first"]["pct"],3)
        self.assertAlmostEqual(d["divisor_vs_first"]["pct"],-600/105)
        t["samples"]["git_aa"] = [102.]*3
        dup = {v["effect"]:v for v in paired(t,"git","aa")}
        self.assertAlmostEqual(dup["interaction"]["pct"],200/102)
        self.assertAlmostEqual(dup["first"]["pct"],300/102)
        self.assertEqual(dup["divisor_vs_first"]["base_us"],105.)

    def test_local_exclusions(self):
        t = fixture()
        t["valid"]["git_first"] = False
        d = {v["effect"]:v for v in paired(t,"git","old")}
        for k in ("first","interaction","rest_given_first","git_minus_release_first","constants_vs_first"):
            self.assertFalse(d[k]["valid"],k)
        for k in ("rest","first_given_rest","all","divisor","constants","git_minus_release_all"):
            self.assertTrue(d[k]["valid"],k)

    def test_numerical_gate(self):
        ok = dict(passed=True, exact=False, strict=True, finite=True, rel_l2=1e-4, max_abs=1e-6)
        self.assertTrue(assess(ok))
        self.assertFalse(assess(dict(ok,passed=False,rel_l2=.001)))
        self.assertFalse(assess(dict(ok,passed=False,same_top1=1,predictions=2),2))
        self.assertRaises(AssertionError, assess, dict(ok,strict=False))

    def test_capture_and_comparisons(self):
        arms = {k:deployments(list("abcdefgh"),k) for k in BLOCKS}
        ok = dict(passed=True, exact=True, strict=True, finite=True, rel_l2=0., max_abs=0.)
        rows = []
        for phase, names in arms.items():
            for a,when in product(names,("before","after")):
                src,_,label = a.partition("_")
                tests = dict(parent=ok,stock=ok)
                if phase=="graph":
                    tests["direct"] = ok
                if a!="stock" and ("git_" if src=="release" else "release_")+label in names:
                    tests["cross"] = ok
                rows.append(dict(phase=phase,arm=a,when=when,output="a"*64,tests=tests))
        kw = dict(model="unet",batch=1)
        self.assertFalse(checks(rows,arms,kw)[1])
        corrupt = deepcopy(rows)
        for z in corrupt:
            if z["phase"]=="graph" and z["arm"]=="git_aa":
                z["output"]="b"*64
            if z["phase"]=="eager" and z["arm"]=="git_rest":
                z["tests"]["stock"]=dict(ok,strict=False,passed=False,exact=False,max_abs=10.)
        _,errors,v = checks(corrupt,arms,kw)
        self.assertEqual(len(errors),4)
        self.assertFalse(v["graph","git_aa"])
        self.assertTrue(v["eager","git_rest"])
        self.assertRaises(AssertionError,checks,rows[:-1],arms,kw)

    def test_path(self):
        y = shape(["loss","gain","loss","bounded","gain","gain"])
        self.assertEqual((y["first_gain"],y["permanent"],y["loss_after_gain"],y["opposite"]),(2,5,1,1))
        self.assertIsNone(shape(["loss","gain","unresolved"])["permanent"])
        self.assertIsNone(shape(["bounded"])["first_gain"])
        self.assertEqual(forecast([dict(delta0=2),dict(delta0=-5)],2,100),(-3,4))

    def test_complete_synthetic_analyzer(self):
        rows = []
        for (m,s,b),values in sites().items():
            for p,src,base in product(BLOCKS,ORIGINS,BASES):
                t = fixture(p,len(values))
                t.update(model=m,size=s,batch=b)
                rows.extend(dict(v,run=r,request=i) for v in paired(t,src,base)
                            for r,i in product(range(3),range(N)))
        runs, cells = summarize(rows)
        curve, summaries = paths(cells,runs)
        self.assertEqual(len(curve),CURVE)
        self.assertTrue(all(x["joint"]==x["classification"] for x in cells if "joint" in x))
        self.assertEqual(sum(x["opposite"] for x in summaries),len(summaries))
