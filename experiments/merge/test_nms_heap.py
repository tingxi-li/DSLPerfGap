from unittest import TestCase
import numpy as np
from hashlib import sha256

from .nms_heap_plan import ARMS,DATA,MODES,PAIRS,CENTERS,mask,policy,schedule,processes
from .nms_heap_report import inputs,test as paired_test,band,verdict,differences


class HostBoundary(TestCase):
    def test_workloads(self):
        self.assertEqual(len(set(DATA)),9)
        self.assertEqual(mask(16384),32*1024**2)
        self.assertEqual(mask(16384)-mask(16383),2048)
        self.assertEqual(policy("native"),{})
        for k,m in zip(CENTERS,MODES[1:]):
            self.assertEqual((k+63)//64,(k-1+63)//64)
            cut=int(policy(m)["MALLOC_MMAP_THRESHOLD_"])
            self.assertLess(mask(k-1),cut)
            self.assertLess(cut,mask(k))
        for r in range(3):
            self.assertCountEqual(processes(r),MODES)
            self.assertCountEqual(schedule(r,False),DATA)
            self.assertEqual(len(schedule(r,True)),4)
        for kind in ("same","disjoint"):
            x=np.array([[0,0,1,1],[2 if kind=="disjoint" else 0,0,3 if kind=="disjoint" else 1,1]],
                       dtype=np.float32)
            a=np.arange(2 if kind=="disjoint" else 1,dtype=np.int64)
            def digest(value):
                return sha256(value.tobytes()).hexdigest()
            info=dict(n=2,kept=len(a),threshold=.7,ties=0,invalid_area=0,sizes=[2],
                      boxes=digest(x),scores=digest(np.array([1.,1.-1/32768],dtype=np.float32)),
                      labels=digest(np.zeros(2,dtype=np.int64)),oracle=digest(a))
            inputs(info,2,kind)
            with self.assertRaises(AssertionError):
                inputs(dict(info,oracle=""),2,kind)

    def test_duplicate_gate(self):
        b=band(range(1,24))
        self.assertEqual((b["lo"],b["hi"],b["joint_lo"],b["joint_hi"]),(7,17,3,21))
        def fake(x=1.21,dup=1.,valid=1):
            result=[]
            for r in range(3):
                series={k:[100.*v]*23 for k,v in zip(ARMS["copy"],(1.,dup,x if r else 1.0))}
                result.append(dict(run=r,valid=valid if r==0 else 1,**paired_test(series,PAIRS[0])))
            return verdict(result)
        self.assertEqual(fake()["strict"],"loss")
        self.assertEqual(fake(dup=1.025)["decision"],"open")
        self.assertEqual(fake(dup=1.10)["decision"],"unstable")
        self.assertEqual(fake(.8)["strict"],"gain")
        self.assertEqual(fake(valid=0)["decision"],"invalid")

    def test_transitions(self):
        outcomes=[]
        for m in MODES:
            for n,g in DATA:
                for pr in PAIRS:
                    tag="gain" if n>=16384 else "loss"
                    outcomes.append(dict(mode=m,pr=pr,phase="op" if pr else "copy",
                                         geometry=g,n=n,decision=tag,strict=tag,old_us=1,new_us=1))
        pairs=list(differences(outcomes))
        self.assertEqual(len(pairs),141)
        self.assertEqual(sum(t["strict_flip"] for t in pairs),24)
        self.assertTrue(all(t["n1"]==t["n2"] or t["n2"]-t["n1"]==1 for t in pairs))
