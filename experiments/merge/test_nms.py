"""Pure CPU protocol and numerical tests for the detector extension."""
from dataclasses import replace
import itertools
import math
import unittest

import numpy as np

from .nms_assets import MODELS, TWO_STAGE, verify
from .nms_budget import RULES, forecast, pick
from .nms_cases import CONFIGS, PAIRS, contrasts, full_arms, local_arms, requests, setting, sites
from .nms_design import (
    ARMS, ENDPOINTS, Input, PANELS, SENTINEL, analytic, counts, expected_mask, family,
    generated, greedy, input_seed, inputs, labels, occupancy, preflight, stages)
from .nms_detector_report import certified, classify, components, envelopes, order, paired, stable
from .nms_report import compare, decision, effects, rank
from .nms_source import CUTS, verify as verify_history


class Protocol(unittest.TestCase):
    def test_history(self):
        self.assertEqual(tuple(verify_history()),tuple(PAIRS))
        for pr, names in ENDPOINTS.items():
            for name, cut in zip(names,CUTS[pr],strict=True):
                if cut is None:
                    self.assertEqual(ARMS[name].path(99999),"offset")
                else:
                    self.assertEqual(ARMS[name].path(cut),"offset")
                    self.assertEqual(ARMS[name].path(cut+1),"loop")
        self.assertEqual(ARMS["host5"].wrapper, ARMS["gpu5"].wrapper)
        self.assertEqual(ARMS["host25"].wrapper, ARMS["gpu25"].wrapper)
        self.assertEqual(ARMS["host25"].native, ARMS["host5"].native)

    def test_grid(self):
        self.assertEqual([len(list(inputs(k))) for k in PANELS],[21,48,168])
        self.assertEqual([family(k)//8 for k in PANELS],[37,384,1512])
        self.assertEqual([rank(k) for k in PANELS],[6,4,4])
        for p in PANELS:
            seq = list(inputs(p))
            self.assertEqual(len(seq),len({x.key for x in seq}))
            for x in seq:
                self.assertEqual(len(set(input_seed(x,i) for i in range(4))),4)
                for entries in stages(x).values():
                    all_names = labels(entries)
                    for f in entries:
                        self.assertTrue({f.old,f.duplicate,f.new} <= set(all_names))
            self.assertTrue(any(preflight(t) for t in seq))

    def test_coco(self):
        self.assertEqual(len(verify()[1]),39)
        for m in MODELS:
            panels = []
            for r in range(3):
                design = requests(m,r,False)
                self.assertEqual(len(design),36)
                ids = {int(v["image_id"]) for v,config in design}
                self.assertEqual(len(ids),12)
                smoke = requests(m,r,True)
                self.assertEqual(len(smoke),3)
                self.assertTrue(all(int(t["image_id"]) not in ids for t,c in smoke))
                panels.extend(ids)
            self.assertEqual(len(set(panels)),36)
            self.assertLess(setting(m,"low")[0],setting(m,"default")[0])
            self.assertEqual(setting(m,"low")[1],setting(m,"default")[1])
            self.assertNotEqual(setting(m,"low")[1],setting(m,"limit")[1])

    def test_selection(self):
        self.assertEqual(len(local_arms()),16)
        for m in MODELS:
            full = full_arms(m)
            self.assertEqual(len(full),26 if m in TWO_STAGE else 16)
            for scope,c in contrasts(m):
                self.assertEqual(full[c.old],(c.old,)*len(sites(m)))
                if scope=="all":
                    self.assertEqual(full[c.new],(c.new,)*len(sites(m)))
                else:
                    parent, merged = PAIRS[c.pr]
                    self.assertEqual(full[c.new],tuple(merged if s==scope else parent for s in sites(m)))


class Oracles(unittest.TestCase):
    def test_generator(self):
        for x in inputs("batched"):
            boxes,labels,_ = generated(x)
            self.assertEqual(len(counts(labels)),x.classes)
            self.assertGreaterEqual(occupancy(counts(labels)),1/x.classes-1e-12)
            if x.n in (1001,5001,25001):
                prev = generated(replace(x,n=x.n-1))
                np.testing.assert_array_equal(prev[0],boxes[:-1])
                np.testing.assert_array_equal(prev[1],labels[:-1])
            if x.distribution=="skew":
                self.assertEqual(int((labels==0).sum()),x.n-x.n//10)

    def test_two_cpu_oracles(self):
        rng = np.random.default_rng(119)
        for geom in ("same","disjoint","groups"):
            for classes in (1,4,80):
                b,c,g = generated(Input("ordinary",237,geom,classes,"even"))
                s = rng.random(len(b)).astype(np.float32)
                s[5::17] = 1
                np.testing.assert_array_equal(analytic(s,c,g),greedy(b,s,c))

    def test_exact_overlap_threshold(self):
        b = np.array([[0,0,2,2],[0,0,1,2],[0,0,1.25,2],[0,0,2,2]],dtype=np.float32)
        s = np.array([.9,.8,.7,.6],dtype=np.float32)
        np.testing.assert_array_equal(greedy(b,s,np.array([0,0,0,1]),.5),[0,1,3])

    def test_words(self):
        for n in (63,64,65,129):
            order = np.random.default_rng(n).permutation(n)
            for geom in ("same","disjoint","groups"):
                x = Input("ordinary",n,geom)
                group = generated(x)[2][order]
                for skip in (False,True):
                    mask = expected_mask(x,order,skip)
                    for i in range(n):
                        for j,w in enumerate(mask[i]):
                            if skip and i//64>j:
                                self.assertEqual(w,SENTINEL)
                                continue
                            expected = sum(1<<(h%64) for h in range(j*64,min((j+1)*64,n))
                                           if (i//64!=j or h>i) and group[i]==group[h])
                            self.assertEqual(int(w)%(1<<64),expected)


class Decisions(unittest.TestCase):
    def test_margins(self):
        x = Input("ordinary",256,"groups")
        spec, *_ = stages(x)["one"]
        keys = [spec.old,spec.duplicate,spec.new]
        v = {t:[10.]*31 for t in keys}
        v[spec.new] = [13.]*31
        raw = [next(compare(dict(samples=v,order=[keys]*31),[spec],dict.fromkeys(keys,True),
                            dict(n=256,panel="ordinary",run=r),False)) for r in range(3)]
        self.assertEqual(decision(raw),"loss")
        self.assertEqual(decision(raw,"order_"),"loss")
        raw[1]["dup_lo"] = 1.2
        self.assertEqual(decision(raw),"open")
        raw[1]["stable"] = 0
        self.assertEqual(decision(raw),"unstable")
        raw[0]["valid"] = 0
        self.assertEqual(decision(raw),"invalid")

    def test_same_image(self):
        spec = next(x for scope,x in contrasts("mask") if x.pr==8766)
        samples = {"host5":[100,120,100],"host5_aa":[100,120,100],"gpu5":[90,108,90],
                   "p8766_rpn":[96,115.2,96],"p8766_roi":[94,112.8,94]}
        self.assertAlmostEqual(paired(samples,spec)["ratio"],.9)
        c = components(samples,spec)
        self.assertAlmostEqual(c["residual"],0)
        self.assertAlmostEqual(c["extra"],-.06)
        self.assertEqual(order(range(12)),(5.5,2.,9.))

    def test_two_confirmations(self):
        group = [dict(run=r,ratio=1.05,ratio_dup=1.04,aa=1.001,aa_us=1,
                      active=1,valid=1,phase="full") for r in range(3) for j in range(12)]
        cost = envelopes(group,"ratio")
        self.assertEqual(classify(group,cost),"loss")
        self.assertEqual(certified(group),(1.04,1.05))
        for v in group:
            v["active"] = 0
        self.assertEqual(classify(group,cost),"inactive")
        group[0]["valid"] = 0
        self.assertEqual(classify(group,cost),"invalid")
        for v in group:
            v["aa"] = 1.01
        self.assertFalse(stable(group))
        for v in group:
            v["phase"] = "rpn"
        self.assertTrue(stable(group))


class SmallBudgets(unittest.TestCase):
    @staticmethod
    def rows():
        return [dict(model="faster",pr=8925,phase=site,run=0,slot=slot,
                     n=slot+1 if site=="rpn" else 5000+slot,old_path="offset" if site=="rpn" or slot==0 else "loop",
                     new_path="offset",delta=-2. if site=="rpn" else 5.,query_us=1.)
                for slot in range(12) for site in sites("faster")]

    def test_all_policies(self):
        rows = self.rows()
        for k,rule in itertools.product((2,4),RULES):
            chosen = pick(rows,k,rule)
            self.assertEqual(chosen.shape,(math.comb(24,k) if rule=="uniform" else 1,k))
            self.assertTrue((np.diff(np.sort(chosen,axis=1),axis=1)>0).all())
            altered = [dict(row,delta=1000,query_us=.01) for row in rows]
            np.testing.assert_array_equal(chosen,pick(altered,k,rule))
        np.testing.assert_array_equal(pick(rows,2,"boundary"),[[1,3]])
        np.testing.assert_array_equal(pick(rows,2,"path"),[[0,3]])
        np.testing.assert_array_equal(pick(rows,2,"extremes"),[[0,23]])
        np.testing.assert_array_equal(pick(rows,4,"site"),[[6,18,7,19]])

    def test_exact_uniform(self):
        raw = self.rows()
        y = forecast(raw,2,"uniform",100,1.08)
        self.assertAlmostEqual(y["warning"],1-math.comb(12,2)/math.comb(24,2))
        self.assertAlmostEqual(y["predicted_pp"],3)
        self.assertEqual(y["timed_us"],2)
        y = forecast(raw,2,"site",100,1.08)
        self.assertAlmostEqual(y["mae_pp"],5)
