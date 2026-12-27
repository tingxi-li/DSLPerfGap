"""Small exhaustive checks on warning arithmetic and the two clock domains."""
from itertools import product
import unittest

from .deployment_signals import decisions,flags,signals
from .deployment_warnings import accuracy,combined,count,summarize
from .policies import POLICIES


def setting(outcome,prob,**kw):
    return dict(label=outcome,status="eligible" if outcome in ("slower","inside","faster","unresolved") else outcome,
                review_uniform=prob,signed_error=None,**kw)


class TestWarnings(unittest.TestCase):
    def test_constant_limit(self):
        for h,b,n in product(range(5),repeat=3):
            if not h+b+n:
                continue
            v=[setting(s,7/16) for s in ["slower"]*h+["faster"]*b+["inside"]*n]
            for opposed in (0,1):
                stats=count(v,"review_uniform",opposed)
                loss=h*9/16+(b+n*(1-opposed))*7/16
                self.assertEqual(stats["err"],loss)
                self.assertEqual(stats["floor"],min(h,b+n*(1-opposed)))
                self.assertEqual(stats["conflict_direct"],int(h*b>0))
                self.assertEqual(stats["gains_if_no_misses"],b*int(h>0))
                self.assertEqual(stats["misses_if_no_gains_flagged"],h*int(b>0))
                for k in ("always","never"):
                    self.assertGreaterEqual(count(v,k,opposed)["err"],stats["floor"])

    def test_shared_review_draw(self):
        q=[setting("slower",.7),setting("faster",.2)]
        with self.assertRaises(AssertionError):
            count(q,"review_uniform",0)
        v=[setting(w,.5) for w in ("slower","inside","faster","unresolved","bypass","invalid","unstable")]
        a=count(v,"review_uniform",0)
        self.assertEqual((a["selected"],a["eligible"],a["decided"],a["warn_unresolved"]),(7,4,3,.5))
        self.assertEqual(a["alerts"],2.)
        self.assertEqual(accuracy(a)["bound"],1/3)
        b=count([setting("invalid",.7)],"review_uniform",0)
        self.assertIsNone(accuracy(b)["rate"])
        t=combined([dict(**u,**accuracy(u)) for u in (a,b)])
        self.assertEqual(t["prs"],2)
        self.assertEqual(t["prs_decided"],1)
        self.assertEqual(t["equal_rate"],.5)

    def test_forecast_and_thresholds(self):
        q=signals(40,True,2,1.2,4000,1.01,1.02)
        self.assertEqual(q["forecast"],1.02)
        self.assertFalse(decisions(q,.01)["local20"])
        self.assertFalse(decisions(q,.01)["single_site"])
        self.assertTrue(decisions(q,.01)["projected"])
        self.assertFalse(decisions(q,.02)["projected"])
        self.assertFalse(decisions(q,.02)["complete"])
        self.assertFalse(decisions(dict(q,local=1.3),.01)["local20us"])
        for active,compatible in ((40,False),(0,True)):
            info=signals(active,compatible,2,1.21,4000,1.01,1.02)
            self.assertIsNone(info["forecast"])
            self.assertIsNone(decisions(info,.01)["projected"])
        with self.assertRaises(AssertionError):
            signals(1,True,2,1.2,4000,1.01,1.02)

    def test_provenance(self):
        prs=[dict(url="a",frame=f,admitted=1,n=8,alarms=1,selected=int(f=="A")) for f in "AE"]
        alerts=[dict(url="a",frame="A",target="relative",budget=2,selected=1,policy=q,
                     alarm=.25 if q=="uniform" else 0) for q in POLICIES]
        s=flags(prs,alerts)
        self.assertEqual(s["a"]["uniform"],.25)
        self.assertEqual(s["a"]["frame"],"A")
        with self.assertRaises(AssertionError):
            flags(prs,alerts[:-1])
        with self.assertRaises(AssertionError):
            flags(prs,[*alerts,alerts[0]])

    def test_alternative_clock(self):
        rows=[]
        for i in (0,1):
            a=signals(20,i,10,1.21,700,1.3,1.3)
            rows.append(dict(**setting("slower",.5),**a,**decisions(a,.01),panel="x",rule="primary",
                             url=str(i),pr=i,source_changed=0,admitted=0))
        urls,frames=summarize(rows)
        f,=[t for t in frames if t["subset"]=="clocks" and not t["opposed"] and t["method"]=="projected"]
        self.assertEqual(f["adverse"],1)
        self.assertFalse(any(t["method"]=="projected" and t["subset"]!="clocks" for t in frames))
        self.assertFalse(any(t["method"].startswith("review") for t in frames))
