"""Independent CPU checks of fixed-coordinate NMS and the paired analysis."""
from collections import Counter
import unittest

import numpy as np

from .nms_design import greedy, SENTINEL, REPEATS
from .nms_rank_design import (ARMS, CELLS, FAMILY, RANK, PHASES, arms, bits,
                              frame, grid, integer, record, tag)
from .nms_rank_report import (block, changes, combine, inspect, reduce_block,
                              reversals, summarize)


def matrix(box,score,threshold):
    """Direct all-pairs IoU in score order, including partially filled words."""
    x=box[np.argsort(-score)]
    area=(x[:,2:]-x[:,:2]).prod(1)
    extent=np.minimum(x[:,None,2:],x[None,:,2:])-np.maximum(x[:,None,:2],x[None,:,:2])
    inter=np.maximum(extent,0).prod(2)
    iou=inter/(area[:,None]+area[None,:]-inter)
    n=len(score)
    out=np.zeros((n,(n+63)//64),np.uint64)
    for i,j in np.transpose(np.where(np.triu(iou>threshold,k=1))):
        out[i,j//64] |= np.uint64(1<<int(j%64))
    out=out.view(np.int64)
    for i in range(n):
        out[i,:i//64]=SENTINEL
    return out


class Star(unittest.TestCase):
    def test_matrix(self):
        for n,s in [(32,2),(32,32),(128,8),(130,65),(130,130)]:
            box,vs = frame(n,s,1)
            for k,(score,limit,idx,out,words) in vs.items():
                np.testing.assert_array_equal(idx,np.argsort(-score))
                np.testing.assert_array_equal(greedy(box,score,np.zeros(n),limit),out)
                np.testing.assert_array_equal(bits(n,s,k),matrix(box,score,limit))
                ranks=np.flatnonzero(np.isin(idx,out))
                self.assertEqual(sum((n+63)//64-i//64 for i in ranks),words)
            np.testing.assert_array_equal(bits(n,s,CELLS[1]),bits(n,s,CELLS[3]))
            if s==2:
                np.testing.assert_array_equal(bits(n,s,CELLS[0]),bits(n,s,CELLS[2]))

    def test_design(self):
        self.assertEqual((len(set(grid())),len(set(grid(True)))),(18,12))
        self.assertFalse(set(grid())&set(grid(True)))
        self.assertEqual((FAMILY,RANK),(2592,5))
        self.assertEqual(len(set(arms())),12)
        for n,s in grid():
            box,vs=frame(n,s,0)
            self.assertFalse(np.array_equal(box,frame(n,s,1)[0]))
            a,b,c,d=[vs[k] for k in CELLS]
            self.assertEqual(tuple(map(lambda t: len(t[3]),(a,b,c,d))), (n//s,n,n-n//s,n))
            self.assertEqual(integer(b[1])-integer(a[1]),1)
            self.assertEqual(a[1],c[1])
            self.assertEqual(b[1],d[1])
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(c[0],d[0])
            movement=a[0].view(np.int32)-c[0].view(np.int32)
            self.assertEqual(dict(Counter(movement)),{k:t for k,t in [(0,n-2*n//s),(-1,n//s),(1,n//s)] if t})
            self.assertEqual(len(np.unique(a[0])),n)
            self.assertEqual(len(np.unique(box,axis=0)),n)
        with self.assertRaises(AssertionError):
            frame(9,4,3)


def scenario(r, wrong=False, offset=None, ratios=(.75,1.5,1.5,1.5)):
    obs={}
    for v,ratio in zip(CELLS,ratios):
        for arm,us in zip(ARMS,(100,100+((offset or {}).get(v,0)),100*ratio)):
            obs[tag(v,arm)]=[us]*REPEATS
    return list(reduce_block(obs,{v:not (v==CELLS[1] and wrong) for v in CELLS},
                             dict(run=r,n=8192,size=8192,phase="one"),False))


class Controls(unittest.TestCase):
    def collect(self,**kw):
        rows=scenario(0)+scenario(1,**kw)+scenario(2)
        return {q["name"]:q for q in combine(rows)}

    def test_controls(self):
        section=self.collect()
        self.assertEqual(len(section),9)
        self.assertEqual(section["interaction"]["ratio"],2)
        self.assertEqual(section["interaction"]["strict"],"loss")
        self.assertEqual(section["score_equal"]["label"],"open")
        self.assertEqual(section[CELLS[0]]["label"],"gain")
        self.assertEqual(section[CELLS[1]]["material"],1)
        edges={z["edge"]:z for z in reversals(section.values())}
        self.assertEqual({k for k,t in edges.items() if t["reversal"]},{"threshold_big","score_below"})
        total=list(summarize([dict(row,n=n,size=s,phase=p) for row in edges.values()
                              for n,s in grid() for p in PHASES]))
        self.assertEqual(len(total),8)
        self.assertEqual(sum(r["strict"] for r in total),72)
        self.assertEqual(sum(r["usable"] for r in total),144)
        varying=changes(dict(zip(CELLS,(np.array([1,2]),np.array([1,2]),np.array([4,1]),np.array([2,1])))))
        np.testing.assert_array_equal(varying["interaction"],[2.,1.])

    def test_missing_or_noisy(self):
        missing=self.collect(wrong=True)
        self.assertEqual({k for k,t in missing.items() if t["label"]=="invalid"},
                         {"equal_big","threshold_big","score_equal","interaction"})
        self.assertEqual(missing["below_small"]["label"],"loss")
        err=self.collect(offset={"below_small":10})
        self.assertEqual(err["below_small"]["strict"],"unstable")
        self.assertEqual(err["interaction"]["label"],"unstable")
        suppressed=self.collect(offset={"below_small":4},ratios=(.75,1.5,1.23,1.5))
        self.assertEqual(suppressed["below_small"]["label"],"open")
        first=scenario(0,ratios=(.95,1.5,1.5,1.5))
        result={q["name"]:q["label"] for q in combine(first+scenario(1)+scenario(2))}
        self.assertEqual(result["below_big"],"open")

    def test_smoke_roundtrip(self):
        n=s=32
        box,vs=frame(n,s,3)
        info={k:record(n,s,k,box,z,bits(n,s,k)) for k,z in vs.items()}
        def control(v):
            u=info[v]
            return dict(indices=u["expected"],kept=u["kept"],same_set=True,exact=True)
        data=[dict(phases=list(PHASES),kind="input",variants=info)]
        for p in PHASES:
            def check(when):
                return dict(phase=p,kind="check",when=when,actual={k:control(k.split("/")[0]) for k in arms()},
                            reference={k:control(k) for k in CELLS},valid=True)
            data.extend([check("before"),dict(phase=p,kind="time",order=[arms()]*3,warm=1,inner=1,
                          wall_s=1.,samples={k:[1.,1.,1.] for k in arms()}),check("after")])
        data.append(dict(kind="end_input"))
        for x in data:
            x.update(n=n,size=s)
        out=dict(inputs=[],checks=[],runs=[])
        block(data,n,s,0,True,out)
        self.assertEqual([len(x) for x in out.values()],[4,64,18])
        self.assertTrue(all(z["valid"] for z in out["runs"]))
        invalid=dict(control(CELLS[0]),indices="wrong")
        with self.assertRaises(AssertionError):
            inspect(info[CELLS[0]],invalid)
        data[3]["reference"][CELLS[0]]=dict(invalid,exact=False,same_set=False)
        data[3]["valid"]=False
        out=dict(inputs=[],checks=[],runs=[])
        block(data,n,s,0,True,out)
        self.assertEqual(sum(1-t["valid"] for t in out["runs"]),4)
        data[2]["order"]=[arms()[1:]]*3
        with self.assertRaises(AssertionError):
            block(data,n,s,0,True,out)


if __name__=="__main__":
    unittest.main()
