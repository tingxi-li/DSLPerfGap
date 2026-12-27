"""No GPUs, training loops, upstream checkouts or network required."""
from collections import Counter
import json
import unittest

from . import light_design as d
from . import light_frame as f
from . import light_decisions as rules
from .stats import lower_rank
from .neighbors_report import effects as previous


def example(y=13,aa=10,pack=1,valid=1):
    m=rules.measure(dict(samples={"old":[10*pack]*31,"new":[y*pack]*31,"aa":[aa*pack]*31},pack=pack))
    return [dict(run=j,valid=valid,cost=1,**m) for j in range(3)]


class Frame(unittest.TestCase):
    def test_selected(self):
        changes=f.changes()
        ledger=f.read(f.LEDGER)
        self.assertEqual(len(ledger),47)
        self.assertEqual(Counter(t["decision"] for t in ledger),dict(paired=5,approximate=1,out=6,**{"other title":35}))
        selected=[t for t in ledger if t["decision"]!="other title"]
        self.assertEqual({int(t["pr"]) for t in selected},set(changes))
        self.assertEqual({int(t["pr"]) for t in selected if t["decision"]=="paired"},set(d.MAIN))
        self.assertEqual(len({changes[p]["account"] for p in d.MAIN}),1)
        self.assertEqual(len({changes[p]["account"] for p in f.FRAME}),2)
        for row in selected:
            self.assertEqual(row["merge"],changes[int(row["pr"])]["merge"])

    def test_source_links(self):
        ledger={int(x["pr"]):x for x in f.read(f.LEDGER)}
        records=f.read(f.MANIFEST)
        self.assertEqual(len(records),48)
        for x in records:
            p=int(x["pr"])
            old=x["side"]=="old"
            self.assertEqual(x["sha"],ledger[p]["parent" if old else "merge"])
            self.assertTrue(x["link"].endswith(f'{x["path"]}#L{x["start"]}-L{x["end"]}'))
            if not old:
                self.assertEqual(x["crosscheck"],f.changes()[p]["tip"])
            if old and p in (1853,1854):
                self.assertEqual(x["crosscheck"],f.BASE)
                self.assertEqual(x["equal"],"file")
            if x["equal"]=="selection":
                self.assertEqual((p,old),(1676,False))

    def test_traceability(self):
        table=d.check()
        self.assertEqual(len(table),408)
        self.assertEqual(Counter(q["source"] for q in table),dict(public=17,integer=167,control=224))
        self.assertEqual(sum(bool(q["calls"]) for q in d.printed()),13)
        for p in d.FRAME:
            rows,edits=d.construct(p)
            sources={x["index"] for x in rows if x["source"]=="public"}
            n={x["target"] for x in edits if x["status"]=="test"}
            self.assertFalse(n.intersection(sources))
            self.assertEqual(n|sources,set(range(len(rows))))
            self.assertEqual(len({t["params"] for t in rows}),len(rows))
            for e in edits:
                if e["status"]!="test":
                    continue
                a,b=[json.loads(rows[e[k]]["params"]) for k in ("index","target")]
                self.assertEqual([k for k in a if a[k]!=b[k]],[e["axis"]])
                self.assertEqual(b[e["axis"]],e["value"])
                self.assertEqual(a[e["axis"]],e["start"])
                if p==1853:
                    self.assertLess(b["rows"]*131071,2**31)
                if p==1846:
                    self.assertLess(b["k"],b["experts"])

    def test_fixed_order(self):
        for p in d.FRAME:
            orders,n=d.schedules(p)
            self.assertGreater(n,0)
            self.assertEqual(orders["minimum"][::-1],orders["maximum"])
            self.assertEqual(orders["extremes"][:2],[orders[k][0] for k in ("minimum","maximum")])
            self.assertEqual(len({tuple(t["index"] for t in d.schedule(p,r)) for r in range(4)}),4)
            self.assertEqual(len({d.input_seed(p,r) for r in range(4)}),4)

    def test_public_gate(self):
        for p in d.FRAME:
            q=[r for r in d.printed() if r["pr"]==p]
            t=rules.estimate([x["before_us"] for x in q],[x["after_us"] for x in q])
            self.assertEqual(t["passed"],1)
            self.assertGreater(t["speed"],1.10)
        self.assertEqual(rules.estimate([11],[10])["passed"],1)
        self.assertEqual(rules.estimate([10,100],[12,10])["passed"],1)
        self.assertEqual(rules.estimate([10,100],[13,10])["passed"],0)


class Confirmation(unittest.TestCase):
    def test_two_rounds(self):
        self.assertEqual(rules.author(dict(samples={"old":[2]*7+[8]*7,"new":[1]*14}))["author_speed"],5)
        self.assertEqual(rules.author(dict(samples={"old":[7]*11,"new":[2]*11}))["author_speed"],3.5)
        self.assertEqual(rules.RANK,lower_rank(31,rules.LIMIT))

    def test_order_bounds(self):
        x=example()
        self.assertEqual(rules.outcome(x)["joint_plus2"],1)
        for count,loss,joint in ((3,1,1),(4,1,0),(10,1,0),(11,0,0)):
            y=[11]*count+[13]*(31-count)
            x[2].update(rules.measure(dict(samples=dict(old=[10]*31,aa=[10]*31,new=y))))
            t=rules.outcome(x)
            self.assertEqual((t["loss"],t["joint_loss"]),(loss,joint))
        x=example(8)
        self.assertEqual(rules.outcome(x)["gain"],1)
        x[2]=example(13)[2]
        self.assertEqual(rules.outcome(x)["status"],"open")

    def test_alignment_with_earlier_grid(self):
        for y in (7,9,10,11,12,13):
            for aa in (10,11,13):
                rows=example(y,aa)
                for x in rows:
                    x.update(aa_ok=x["stable"],phase="graph",primary=1)
                    for side in ("old","new"):
                        for key in ("names","block","grid"):
                            x[side+"_"+key]="dummy"
                prior=previous(dict(overlap="new",pr=1675),rows,{})
                result=rules.outcome(rows)
                for k in ("loss","gain","alarm","located","status","plus2","stable"):
                    self.assertEqual(result[k],prior[k])

    def test_delta_and_ratio(self):
        rows=example(12,10,10)
        self.assertEqual(rules.outcome(rows)["alarm"],0)
        self.assertEqual(rules.outcome(rows)["delta"],2)
        self.assertEqual(rules.outcome(example(15,12))["status"],"unstable")
        self.assertEqual(rules.outcome(example(12.5,11))["status"],"open")
        self.assertEqual(rules.outcome(example(13,10,1,0))["status"],"invalid")

    def test_screen_alone_cannot_confirm(self):
        rows=example(10)
        rows[0]=example(18)[0]
        t=rules.outcome(rows)
        self.assertEqual((t["alarm"],t["loss"],t["located"]),(1,0,0))
        rows=example(18)
        rows[0]=example(10)[0]
        t=rules.outcome(rows)
        self.assertEqual((t["alarm"],t["loss"],t["located"]),(0,1,0))


if __name__=="__main__":
    unittest.main()
