"""CPU checks for request partitions and additional mechanism controls."""
from unittest import TestCase
import numpy as np

from .design import read
from .parallel_design import PARTS,screen,scale,trace,workload
from .partitions import FILE,index,summary,document_components
from .pivot_design import LEVELS,MODELS,SIZES,cases,iteration_count,row,slots


class ProbeTests(TestCase):
    def test_groups(self):

        table=list(summary(index(read(FILE))))
        self.assertEqual(len(table),154)
        for col in ("batches","rows"):
            for k in ("screen_overlap","confirm_overlap","reused_within"):
                self.assertTrue(all(not x[col+"_"+k] for x in table))
        self.assertEqual(sum(bool(x["docs_reused_within"]) for x in table),40)
        self.assertTrue(all(x["corpus"]=="gov_report" for x in table if x["docs_reused_within"]))
        self.assertEqual(document_components([["x","y"],["z","x"],["b"],["a","z"]]),2)
        self.assertEqual(document_components([["x"],["z"],["b"],["a","z","x"]]),2)
        self.assertEqual(sum(x["confirm_one_component"] for x in table),21)

    def test_qasper(self):
        seen={}
        for model in MODELS:
            docs=set()
            xp=set()
            for fold in range(3):
                groups=list(slots(model,fold))
                self.assertEqual(len(groups),6)
                for g in groups:
                    self.assertEqual(len(g),128)
                    uids={p[0] for p in g}
                    self.assertEqual(len(uids),8)
                    self.assertEqual({a[0] for a in g[:8]},uids)
                    self.assertTrue(docs.isdisjoint(uids))
                    docs.update(uids)
                    xp.update([p[2] for p in g])
            self.assertEqual((len(docs),len(xp)),(144,2304))
            seen[model]=docs
        self.assertEqual(seen["qwen"],seen["tiny"])

    def test_counterfactual(self):
        self.assertEqual(len(list(cases())),52)
        self.assertEqual([iteration_count(k) for k in LEVELS],[2,3,6,8,11,12])
        for v in SIZES:
            for k in LEVELS:
                p=row(v,k)
                self.assertEqual(p.dtype,np.float32)
                self.assertEqual(p.astype(np.float64).sum(),1.)
                self.assertTrue((p>0).all())
                self.assertGreater(p[0],.5)
                self.assertEqual(int((p!=row(v,2)).sum()),2*(k!=2))
                # Verify the two-pivot branch at each pass, including the terminal pass.
                low,high=0.,float(p.max())
                pp=p.astype(np.float64)
                for i in range(1,30):
                    pivot=(2*high+low)/3
                    self.assertGreaterEqual(pp[pp>pivot].sum(),.5)
                    stop=pp[pp>low].min()==pp[pp<=high].max()
                    low=pivot
                    if stop:
                        break
                self.assertEqual(i,iteration_count(k))
                self.assertEqual((pp>low).sum(),1)

    def test_factor(self):
        rand=np.random.default_rng(47)
        for s in screen():
            d=s["axis"]
            # Test exact view partitions including the two non-powers of two.
            a=rand.integers(0,s["n"],size=s["shape"],dtype=np.int16)==0
            truth=a.any(axis=d)
            for p in PARTS[s["index"]]:
                shape=(*a.shape[:d],p,s["n"]//p,*a.shape[d+1:])
                tmp=a.reshape(shape)
                self.assertTrue(np.shares_memory(a,tmp))
                np.testing.assert_array_equal(tmp.any(axis=d+1).any(axis=d),truth)
        self.assertEqual((trace(1,4097,256,1)["first_grid"],
                          trace(1,4097,256,17)["first_grid"],
                          trace(1,4097,256,241)["first_grid"]),(2,34,482))
        self.assertEqual((trace(4096,4096,1,1)["first_path"],
                          trace(4096,4096,1,8)["first_path"]),("rows","rows"))

    def test_placement(self):
        self.assertEqual(len(list(scale())),14)
        for x in scale():
            o,n=x["outer"],x["n"]
            for pattern in ("packed","dispersed"):
                t=workload(n,o,pattern)
                loc=np.zeros(o*128,dtype=int)
                if pattern=="packed":
                    loc[-o*16:]=n-1
                else:
                    loc[7::8]=n-1
                cost=loc.reshape(-1,128).max(axis=1)//16+1
                self.assertEqual(cost.max(),n//16)
                self.assertEqual(cost.sum(),t["steps"])
                self.assertEqual((cost>1).sum(),t["slow_programs"])
