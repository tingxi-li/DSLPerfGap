"""The graph memory change must keep every effect in its original group of controls."""
from collections import Counter
from itertools import product
from unittest import TestCase

from .gn_prefix_plan import ORIGINS, deployments, sites
from .gn_prefix_pools import CONTROLS, count, groups
from .gn_prefix_report import BASES, paired
from .test_gn_prefix import fixture


class GroupSchedule(TestCase):
    def test_arms(self):
        for key,calls in sites().items():
            names = [x["name"] for x in calls]
            g, e = (deployments(names,mode) for mode in ("graph","eager"))
            panels = groups(key,g,e)
            self.assertEqual(len(panels),count(key))
            copies = Counter(k for p in panels.values() for k in p)
            self.assertEqual(set(copies),set(g))
            self.assertTrue(all(copies[k]==(len(panels) if k in CONTROLS else 1) for k in g))
            self.assertLessEqual(e.keys(),panels[0].keys())
            for i, arms in panels.items():
                for k,v in arms.items():
                    self.assertEqual(v,g[k])
            if len(panels)>1:
                self.assertEqual(key[0],"resnet")
                self.assertEqual([len(p) for p in panels.values()],[18,28,27])

    def test_effects(self):
        initial = fixture(n=53)
        regular = {k:initial[k] for k in ("run","size","model","phase","request")}
        names = list(map(str,range(53)))
        graph,eager = (deployments(names,q) for q in ("graph","eager"))
        panels = groups(("resnet",224,16),graph,eager)
        strip = lambda e:{k:v for k,v in e.items() if k not in ("batch","panel")}
        for source,den in product(ORIGINS,BASES):
            want = {e["effect"]:strip(e) for e in paired(initial,source,den)}
            got = {}
            for p, plan in panels.items():
                req = dict(**regular,batch=16,panel=p,
                           samples={k:initial["samples"][k] for k in plan},valid=dict.fromkeys(plan,True))
                for e in paired(req,source,den):
                    if not e["effect"].startswith("repeat_panel"):
                        self.assertNotIn(e["effect"],got)
                        got[e["effect"]] = strip(e)
            self.assertEqual(want,got)

    def test_each_has_its_own_old(self):
        row = fixture(n=53)
        row.update(batch=16,panel=2)
        row["samples"] = {"stock":[100.]*3,"git_old":[20.]*3,"git_aa":[21.]*3,"git_p12":[22.]*3}
        row["valid"] = dict.fromkeys(row["samples"],True)
        a, b = (list(paired(row,"git",base)) for base in BASES)
        self.assertEqual(a[1]["pct"],10.)
        self.assertAlmostEqual(b[1]["pct"],100/21)
        self.assertEqual(a[1]["aa_pct"],5.)
        self.assertEqual(list(paired(row,"release","old")),[])
        row["valid"]["git_aa"] = False
        self.assertEqual(list(paired(row,"git","old"))[1]["valid"],0)
