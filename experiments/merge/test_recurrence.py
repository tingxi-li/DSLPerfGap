import unittest

from .recurrence import COHORTS,FIELDS,history_order,menu,overlap,policies,population
from .policies import FIXED


def endpoints(i,sign,warn,lower):
    return dict(index=str(i),gain=int(sign<0),harmed=int(sign>0),robust=int(sign>0),
                lower=lower,seconds0=i,alarm=warn,**{k:i for k in FIXED})


def examples():
    return [(endpoints(i+1,a,0,lo),endpoints(i+1,b,w,1)) for i,(a,b,w,lo) in enumerate([
        (-1,1,1,.8),(1,1,1,1.4),(1,-1,0,1.5),(0,0,1,1.0)])]


class TestRecurrence(unittest.TestCase):
    def test_neighbors(self):
        pairs=[u for f in COHORTS for u in population(f)]
        self.assertEqual(sum(p["adjacent"] for p in pairs),14)
        self.assertTrue(all(p["old_date"]<p["date"] for p in pairs))
        self.assertIn(("67977","107287",0),[(p["prev"],p["pr"],p["adjacent"]) for p in pairs])

    def test_keys(self):
        t=[dict(n=str(i),dtype="i64") for i in range(16)]
        self.assertEqual(len(menu(t,("n","dtype"))),16)
        with self.assertRaises(AssertionError):
            menu(t,("dtype",))
        self.assertIn("opt",FIELDS["ort"])
        self.assertIn("layout",FIELDS["aten"])

    def test_overlap_and_order(self):
        p=examples()
        z=overlap(p)
        self.assertEqual([z[k] for k in ("n","same","opposite","neither","prev_harm","harm")],
                         [4,1,2,1,2,2])
        self.assertEqual(history_order(p),[2,1,3,0])
        for _,t in p:
            t["lower"]=9999
            t["harmed"]=0
        self.assertEqual(history_order(p),[2,1,3,0])

    def test_cost_and_first(self):
        sample={(t["policy"],t["budget"]):t for t in policies(examples())}
        self.assertEqual(sample["history",1]["located"],0)
        self.assertEqual(sample["history","prior_count"]["located"],1)
        self.assertEqual(sample["history",3]["seconds"],5.)
        self.assertEqual(sample["uniform",1]["located"],.5)
        self.assertEqual(sample["uniform",1]["unconfirmed"],.25)
        self.assertEqual(sample["path",1]["cases"],1)

    def test_no_history(self):
        g=examples()
        for u,v in g:
            u["harmed"]=0
        cases=[z for z in policies(g) if z["budget"]=="prior_count"]
        self.assertTrue(cases and all(x["count"]==x["cases"]==x["seconds"]==x["hit"]==0 for x in cases))
