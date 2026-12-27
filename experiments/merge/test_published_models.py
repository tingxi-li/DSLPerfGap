from unittest import TestCase
from .published_models import compare,summarize,SIZES


class Coverage(TestCase):
    def test_status(self):
        raw=[("slower",1.3),("faster",.7),("invalid",""),("unstable",1.4),
             ("unresolved",.85),("inside",1.)]
        items=[compare(11053,"table",dict(model="BERT"),label,ratio,str(j))
               for j,(label,ratio) in enumerate(raw)]
        out=summarize(items)
        self.assertEqual(out["settings"],6)
        self.assertEqual(out["eligible"],4)
        self.assertEqual((out["loss_models"],out["gain_models"],out["both"]),(1,1,1))
        self.assertEqual(items[3]["ratio"],"")
        self.assertEqual(items[4]["status"],"unresolved")
        self.assertRaises(AssertionError,summarize,[*items,items[0]])

    def test_cohort(self):
        self.assertEqual(len(SIZES),8)
        self.assertEqual(sum(SIZES.values()),552)
