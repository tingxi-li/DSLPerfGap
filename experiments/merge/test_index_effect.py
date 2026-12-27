import unittest
from .index_effect import differences,estimates,invariant,placement,rank_maximum,ratios,sign


def times(k,other=1):
    return estimates({"old":[k]*31,"new":[2*k]*31,"aa":[other*k]*31})


class IndexSensitivity(unittest.TestCase):
    def test_common_change(self):
        table=[]
        for r in range(3):
            for j in range(6):
                for i,p in enumerate(("real","shuffle")):
                    table.append(dict(pr=1046,model="test",batch=1,length=128,rank=None,
                                      prep="repeat",run=r,request=j,pattern=p,**times((j+1)*(1+i))))
        summary,=differences(list(ratios(table)))
        self.assertEqual(summary["old_x10"],1)
        self.assertEqual(summary["new_x20"],1)
        self.assertEqual(summary["effect"],1)
        self.assertEqual(summary["both_x10"],0)
        for p in table:
            if p["pattern"]=="shuffle":
                p.update(times(1,1.25))
                p["effect"]*=1.25
                p["alternate"]*=1.25
        second,=differences(list(ratios(table)))
        self.assertEqual(second["effect_x20"],1)
        self.assertEqual(second["both_x10"],0)

    def test_check_names(self):
        def one(p,n):
            return placement(dict(batch=1,length=128,pattern=p),dict(distinct=2,peak_count=65,
                       immediate=n,sumsq=65**2+63**2,spread=3,counts=[65,0,63,0,0,0,0,0]))
        x=one("real",8)
        self.assertEqual(x["busiest"],65/128)
        invariant([x,one("relabel",8)],True)
        with self.assertRaises(AssertionError):
            invariant([x,one("relabel",9)],True)
        self.assertEqual(sign(1.20,1.50,1.2),0)
        self.assertEqual(sign(.62,.80,1.2),-1)

    def test_extrema_not_same_rank(self):
        key=dict(pr=30948,model="test",batch=1,length=128,run=1,request=3,pattern="real")
        rows=[dict(key,rank=i,prep="evict",old=1+i,new=16-2*i,aa=1+i) for i in range(8)]
        x,=rank_maximum(rows,[dict(key,busiest=.5,rank_hhi=.25)])
        self.assertEqual(x["ratio_max"],2)
        self.assertEqual(x["spread_new"],8)


if __name__=="__main__":
    unittest.main()
