import itertools as it
import unittest

from .account_report import INDEX,analyze,matching,read,verify


def row(i,r,a,loss=1):
    return dict(url=str(i),repository=r,account=a,loss=loss,
                eligible=True,admitted=True,harm=loss,repeated=True,plus2=loss)


class GroupCheck(unittest.TestCase):
    def test_graphs(self):
        # All bipartite graphs on three plus three vertices, including no edges.
        edges=list(it.product(range(3),range(3)))
        for mask in range(512):
            p=[row(i,x,y) for i,(x,y) in enumerate(edges) if (1<<i)&mask]
            chosen,r,a=matching(p)
            self.assertEqual(len(chosen),len(r)+len(a))
            brute=max(sum(bool(mask&(1<<(3*x+y))) for x,y in enumerate(m))
                      for m in it.permutations(range(3)))
            self.assertEqual(len(chosen),brute)
            self.assertEqual((chosen,r,a),matching(p[::-1]))

    def test_ties(self):
        q=[row(2,"A",0),row(0,"A",0),row(1,"B",0),row(4,"C",1),row(3,"D",0,0)]
        z,c=analyze(q,"small")
        self.assertEqual(z["matching"],2)
        self.assertEqual({p["url"] for p in c if p["selected"]},{"0","4"})
        self.assertEqual(z["account_min"],1)
        self.assertEqual(z["account_max"],2)
        self.assertAlmostEqual(z["account_average"],1.75)
        q[3].update(repeated=False)
        z,c=analyze(q,"stable",repeat=True)
        self.assertEqual(z["matching"],1)
        self.assertEqual(z["account_min"],0)
        self.assertEqual(z["account_max"],1)
        q[3].update(repeated=True,plus2=0)
        z,c=analyze(q,"abstime",floor=True)
        self.assertEqual(z["account_min"],0)
        self.assertEqual(z["matching"],1)

    def test_frame(self):
        p,g=verify(read(INDEX))
        self.assertEqual((len(p),len(g)),(174,110))
