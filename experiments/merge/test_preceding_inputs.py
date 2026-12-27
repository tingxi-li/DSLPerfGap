import unittest
from math import isclose

from .charge import Input,statistics
from .order_review import metrics
from .preceding_inputs_design import SIZES,STUDIES,draw,sequence
from .preceding_inputs_report import FAMILY
from .predecessor_design import DESIGNS,workload
from .predecessor_stats import precursors
from .stats import lower_rank


class PreviousCall(unittest.TestCase):
    def test_menus(self):
        first=set()
        for source in STUDIES:
            q=sequence(source,0)
            self.assertEqual(len(q),SIZES[source])
            self.assertFalse({18930,18362}&{v["pr"] for v in q})
            self.assertEqual({(v["pr"],v["index"]) for v in q},
                             {(v["pr"],v["index"]) for v in sequence(source,1)})
            self.assertNotEqual(q,sequence(source,2))
            self.assertTrue(all(draw(source,v,1)!=draw(source,v,2) for v in q))
            first.update(v["pr"] for v in q)
        previous={v["pr"] for source in DESIGNS for v in workload(source)}
        self.assertEqual((len(first),len(previous),len(previous|first)),(27,23,50))
        self.assertEqual(lower_rank(31,FAMILY),4)

    def test_diagnostic_predecessor(self):
        seq=("aa","unfold","old","new")
        v=dict(samples={name:[1.]*31 for name in seq},order=[seq]*31)
        strata={(z["target"],z["previous"]):z["n"] for z in precursors(v)}
        self.assertEqual(strata,{("old","control"):31,("control","old"):31,("old","new"):30,("new","old"):31})

    def test_alarm_swap(self):
        a=metrics([0,1],[1,0,0],[0,1,0],[0,1,0])
        self.assertEqual((a["alert"],a["rerouted"],a["found"],a["cases"]),(1,1,1,2))
        b=metrics([0,1],[0,1,0],[1,0,0],[0,1,0])
        self.assertEqual((b["elsewhere"],b["rerouted"],b["unsupported"]),(1,1,0))
        c=metrics([0,1],[0,1],[0,0],[0,0])
        self.assertEqual((c["lost"],c["found"],c["changed"]),(1,0,1))

    def test_random_budget(self):
        alarms=[0,0,1,0,1,0,1,1,0,0,0,1,0,0,0,0]
        labels=[0,0,1,1,0,0,0,1,0,1,0,0,0,1,0,0]
        a=metrics(None,alarms,alarms,labels)
        points=[Input(bool(x),bool(y),(100,200,300)) for x,y in zip(alarms,labels,strict=True)]
        b=statistics(points,"alert")["queries",2]
        self.assertEqual(a["changed"],0)
        for i,j in (("found","found"),("cases","started"),("alert","alarms")):
            self.assertTrue(isclose(a[i],b[j],abs_tol=1e-9))
