from unittest import TestCase
from .author_report import decisions, replay, summarize, matched, RULES, ROUNDS, FRAME


def fake(older):
    first_alert=not older
    return {0:dict(alarm=0,cost=.5 if older else 1.,loss=0,valid=1),
            1:dict(alarm=int(first_alert),cost=.125 if older else .25,loss=0,valid=1),
            2:dict(alarm=1,cost=.75 if older else .125,loss=1,valid=1)}


def process(p,r,rule):
    common=dict(pr=p,run=r,rule=rule,signature="ordered",old_num=8,old_den=10,aa_num=8,aa_den=10)
    return [dict(**t,index=i,extra=int(i>0),**common) for i,t in fake(False).items()]


class ActualOrder(TestCase):
    def test_switch(self):
        out=list(decisions(fake(True),process(10441,0,"unit"),1,"later"))
        q={t["method"]:t for t in out if t["kind"]=="fraction" and t["limit"]==1}
        self.assertEqual(len(out),24)
        # Replay alarms miss the relative clock, whereas with fresh costs
        # that same second alarm would finish. Actual alarms stop on a different input.
        self.assertEqual(q["replay"]["late"],1)
        self.assertEqual(q["replay"]["seconds"],.875)
        self.assertEqual(q["replay"]["over_seconds"],.375)
        self.assertEqual(q["costs"]["located"],1)
        self.assertEqual(q["costs"]["first"],2)
        self.assertEqual(q["costs"]["new_location"],1)
        self.assertEqual(q["alarms"]["hit"],1)
        self.assertEqual(q["actual"]["located"],0)
        self.assertEqual(q["actual"]["unconfirmed"],1)
        self.assertEqual(q["actual"]["admitted_hit"],1)
        self.assertEqual(q["actual"]["changed_location"],0)
        self.assertEqual(q["actual"]["different_trigger"],1)

    def test_gate(self):
        sub=process(10441,2,"extremes")
        sub[0]["valid"]=0
        sub[1].update(valid=0,alarm=0)
        out=list(decisions(fake(True),sub,1,"later"))
        obs,=[t for t in out if (t["kind"],t["limit"],t["method"])==("count",2,"actual")]
        self.assertEqual(obs["admitted"],0)
        self.assertEqual(obs["located"],1)
        self.assertEqual(obs["admitted_located"],0)
        self.assertEqual(obs["invalid"],1)
        self.assertEqual(obs["tests"],2)

    def test_equal_and_exhausted(self):
        old=fake(True)
        args=([0,1,2],old,old,1,(1,1),"seconds")
        t=replay(*args,.125,"actual")
        self.assertEqual((t["seconds"],t["over"],t["alarm"]),(.125,0,0))
        t=replay(*args,.875,"actual")
        self.assertEqual((t["seconds"],t["over"],t["alarm"]),(.875,0,1))

    def test_equal_pr_weight(self):
        records=[]
        logs=[]
        for p in FRAME:
            panel="framework" if FRAME[p]=="FW" else "later"
            for r in ROUNDS:
                for rule in RULES:
                    trial=process(p,r,rule)
                    if r==1:
                        trial[1]["alarm"]=0
                    records.extend(decisions(fake(True),trial,1,panel))
                    logs.extend(trial)
        self.assertEqual(len(list(matched(logs))),408)
        table=list(summarize(records))
        self.assertEqual(len(table),384)
        q,=[t for t in table if (t["kind"],t["limit"],t["method"],t["sample"],t["policy"])==
            ("count",2,"actual","later","unit")]
        self.assertEqual(q["rounds1"],9)
        self.assertEqual(q["located"],3)
        self.assertEqual(q["hit"],9)
        self.assertEqual(q["lost_location"],6)
        self.assertEqual(q["unconfirmed"],6)
        logs[0]["signature"]="different"
        self.assertRaises(AssertionError,list,matched(logs))
