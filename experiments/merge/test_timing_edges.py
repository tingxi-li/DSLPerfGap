"""Endpoint equality is admitted for screening but not for strict effect claims."""
from unittest import TestCase

from .framework_report import selection_median
from .shift_report import compare,diff,ticks
from .topk_switch_report import precise,divide,reportable
from .vtrace_pairs import factors


class TestEdges(TestCase):
    def test_screen(self):
        base=[11.264]*31
        after=[10.240]*31
        raw=after[0]/base[0]
        self.assertGreater(raw,10/11)
        self.assertEqual(selection_median(base,after,raw),10/11)
        self.assertGreater(selection_median(base,[10.240001]*31,10.240001/11.264),10/11)
        self.assertLess(selection_median(base,[10.239999]*31,10.239999/11.264),10/11)

    def test_relative(self):
        def q(new):
            return {"old":[5.120]*31,"aa":[5.120]*31,"new":[new]*31}
        for x,y,expected in [(10.240,11.264,10/11),(11.264,10.240,1.10)]:
            a,b=q(x),q(y)
            values=[p for name,ref,p in compare(a,b) if name=="change"]
            values+= [t for name,t in factors(a,b) if name in ("change","alternate")]
            values.append(reportable(divide(precise(a["new"],a["old"]),
                                            precise(b["new"],b["old"]))))
            self.assertEqual(len(values),5)
            for t in values:
                self.assertEqual(set(t.values()),{expected})
                self.assertEqual(diff(True,True,t["lower"],t["upper"]),"unresolved")

    def test_tick_precision(self):
        self.assertEqual(ticks([1.234567]),[1234567])
        for invalid in ([1.2345671],[0],[-1.0]):
            with self.assertRaises(AssertionError):
                ticks(invalid)
