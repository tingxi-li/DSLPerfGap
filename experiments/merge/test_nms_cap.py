"""CPU invariants for the held-out proposal experiment."""
from copy import deepcopy
import unittest

from .nms_cap_plan import (
    AVAILABLE, CELLS, FULL_ARMS, HIGH, LOW, N_IMAGES, Q, SCOPES, differences, edges,
    images, num_effects, phase, requests, settings)
from .nms_cap_report import TAILS, aa_pass, bounds, check_design, compare, decide, lower_rank


def fake(ratio=1.2):
    return [dict(slot=i,image_id=i*3+555,run=i%3,phase="full",valid=1,active=1,
                 ratio=ratio,ratio_dup=ratio,aa=1,aa_us=0) for i in range(N_IMAGES)]


def bank():
    result = {}
    for cell in CELLS:
        b,s,k = cell
        size = {"actual":5,"shuffled":5,"five":5,"ten":10,"eighty":80}[k]
        result[phase(cell)] = dict(boxes=b,scores=s,labels=k,n=800,threshold=.7,nclasses=size,
                                   sizes=[800//size]*size,ties=0,invalid_area=0)
    return result


class CapTest(unittest.TestCase):
    def test_no_overlap(self):
        ids = {int(v["slot"]) for v in images()}
        self.assertEqual(ids,set(range(AVAILABLE,AVAILABLE+36)))
        jobs = [job for r in range(3) for job in requests(r,False)]
        self.assertEqual(len(jobs),72)
        self.assertEqual({(int(v["slot"]),cap) for v,cap in jobs},{(s,c) for s in ids for c in (LOW,HIGH)})
        for r in range(3):
            self.assertFalse(ids.intersection(int(v["slot"]) for v,_ in requests(r,True)))

    def test_scope_and_edges(self):
        self.assertEqual(FULL_ARMS[SCOPES["rpn"].new],(Q.new,Q.old))
        self.assertEqual(FULL_ARMS[SCOPES["roi"].new],(Q.old,Q.new))
        self.assertEqual(FULL_ARMS[SCOPES["all"].new],(Q.new,Q.new))
        self.assertEqual(len(settings(LOW)),2)
        self.assertEqual(len(settings(HIGH)),21)
        self.assertEqual((num_effects(),len(set(differences()))),(29,40))
        self.assertEqual(len(list(edges())),36)
        for dim,a,b in edges():
            xx,yy = settings(HIGH)[a],settings(HIGH)[b]
            self.assertEqual([k for k,x,y in zip(("boxes","scores","groups"),xx,yy) if x!=y],[dim])
        self.assertEqual(lower_rank(36,TAILS),8)

    def test_audit(self):
        x = bank()
        check_design(x)
        for key,wrong in [("n",801),("threshold",.5),("scores","drift"),("ties",1),
                          ("sizes",[128,192,160,160,160])]:
            bad = deepcopy(x)
            bad["rpn-actual-actual-shuffled"][key]=wrong
            with self.assertRaises(AssertionError):
                check_design(bad)
        x["rpn-actual-actual-eighty"]["sizes"][:2] = [3,10]
        with self.assertRaises(AssertionError):
            check_design(x)

    def test_image_pairing(self):
        a,b = fake(),fake()
        for i,t in enumerate(a):
            t["ratio"] = 1+i
            b[i]["ratio"] = (1+i)*2
        b[0].update(valid=0,active=0)
        xs = list(compare(a,b[::-1]))
        self.assertEqual((sum(t["valid"] for t in xs),sum(t["active"] for t in xs)),(35,36))
        self.assertTrue(all(t["ratio"]==2 and t["ratio_dup"]==1 for t in xs))
        b[0]["image_id"] += 1
        with self.assertRaises(AssertionError):
            list(compare(a,b))

    def test_both_references_every_run(self):
        rows = fake(1.201)
        meta = dict(valid=36,stable=1,active=36)
        full = lambda:dict(**meta,**bounds(rows))
        self.assertEqual(decide(full(),True,False,True),"loss")
        for v in rows:
            if v["run"]==2:
                v["ratio_dup"] = 1.20
        self.assertEqual(decide(full(),True),"open")
        self.assertEqual(decide(full()),"loss")
        self.assertEqual(decide({**full(),"joint_lo":.999},joint=True),"open")
        self.assertEqual(decide({**full(),"valid":35}),"invalid")
        self.assertEqual(decide({**full(),"stable":0}),"unstable")
        self.assertEqual(decide({**full(),"active":0}),"inactive")
        self.assertEqual(decide({**meta,**bounds(fake(1.01))}),"bounded")
        self.assertEqual(decide({**meta,**bounds(fake(.999))},contrast=True),"down")

    def test_duplicate(self):
        rows = fake()
        self.assertTrue(aa_pass(rows))
        for x in rows:
            if x["run"]==0:
                x.update(aa=1.01,aa_us=3)
        self.assertFalse(aa_pass(rows))
        for x in rows:
            x.update(phase="rpn")
        self.assertTrue(aa_pass(rows))
        for x in rows:
            if x["run"]==1:
                x.update(aa=1.06,aa_us=-2)
        self.assertFalse(aa_pass(rows))
        for x in rows:
            x.update(aa_us=1.99)
        self.assertTrue(aa_pass(rows))


if __name__=="__main__":
    unittest.main()
