"""Closed-form checks for prefix forecasts. No device or model data."""
from unittest import TestCase
from .request_cost import label, screen, record, summarize


def panel():
    def trial(h):
        return {"old":[100+10*h]*7,"aa":[100+10*h]*7,"new":[50+15*h]*7}
    return {i:{f"through{h}":trial(h) for h in (0,1,2,4,8,16,32)} for i in range(6)}


def sample():
    row=dict(mode="matched",model="test",prompt=1024,through32_ratio=530/420,
             through32_lower=1.24,through32_upper=1.28,through32_material="1")
    return list(record(row,panel(),True))


class RequestCost(TestCase):
    def test_same_input_reversal(self):
        s=panel()
        self.assertLess(screen(s,1,"prefix")[0],.99)
        self.assertAlmostEqual(screen(s,1,"step")[0],1.5)
        self.assertAlmostEqual(screen(s,1,"separate")[0],530/420)
        s[0].pop("through32")
        self.assertAlmostEqual(screen(s,1,"separate")[0],530/420)

    def test_one_cost(self):
        checks=sample()
        first=[c for c in checks if c["h"]==1]
        self.assertEqual({x["cost_us"] for x in first},{6*7*(110+110+65)})
        self.assertEqual([x["hit"] for x in first],[0,1,1])
        self.assertEqual([x["wrong"] for x in first],[1,0,0])
        self.assertEqual(checks[0]["cost_us"],0.)
        self.assertEqual(checks[-1]["fraction"],1.)

    def test_margin(self):
        self.assertEqual(label(.99,1.01),"unresolved")
        self.assertEqual(label(.990001,1.00999),"bounded")
        self.assertEqual(label(1.01,1.02),"unresolved")
        self.assertEqual(label(.96,.98999),"gain")

    def test_withdrawal(self):
        cases=[sample()[1] for _ in range(8)]
        cases[3]["include"]=0
        cases[4]["screen_stable"]=0
        a,b=list(summarize(cases))
        self.assertEqual([a["covered"],b["covered"]],[7,6])
        self.assertEqual(a["seconds"],b["seconds"])
        self.assertEqual(a["wrong"],7)
        self.assertEqual(b["mae"],a["mae"])
