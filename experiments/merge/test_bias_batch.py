"""Guard against leaks between model labels and a batch-specific parent measurement."""
import unittest
from .bias_batch import evaluate,forced,paired,reduce_local,forecasts,SCHEDULES


class Groups(unittest.TestCase):
    def test_forced(self):
        self.assertEqual(forced(["loss","bounded","gain","loss","unstable","unresolved"]),2)
        self.assertEqual(forced(["loss","unresolved"]),0)
        self.assertEqual(forced(["gain","bounded"]),0)

    def test_match(self):
        a=[dict(ids=str(i),request=i,warm="11",pct=i,delta=1) for i in range(9)]
        b=[dict(r,ids="|".join(str(i+j) for j in range(16)),pct=2*i) for i,r in enumerate(a)]
        t=paired(a,b[::-1])
        self.assertEqual([t[x] for x in ("pp_lo","pp_med","pp_hi")],[-7,-4,-1])
        self.assertEqual(t["us_med"],0)
        b[3]["ids"]=b[0]["ids"]
        with self.assertRaises(AssertionError):
            paired(a,b)

    def test_forecast(self):
        items=[dict(site=i,group=g,delta0=v) for i,(g,v) in enumerate([(0,1),(1,-1),(0,6)])]
        self.assertEqual(reduce_local(items[::-1]),dict(first=(1,3),shape=(2,1),all=(3,6)))
        q=dict(model="m",dtype="d",panel="scope")
        t=dict(observed0=2.5,pct=1.1,stable=1,label1="loss",label2="bounded",label5="bounded")
        p={"1":dict(t,old0=100),"16":dict(t,old0=400)}
        cases={("m","d",s):items for s in SCHEDULES}
        pred=list(forecasts(q,p,cases))
        self.assertEqual(len(pred),28)
        p["1"].update(pct=-37.,observed0=-1.5,label1="gain")
        after=list(forecasts(q,p,cases))
        self.assertEqual([x["prediction"] for x in pred if x["method"]!="observed"],
                         [x["prediction"] for x in after if x["method"]!="observed"])
        self.assertEqual([x["prediction"] for x in pred if x["method"]=="all" and
                          x["denom"]=="batch" and x["batch"]=="16"],[1.5]*2)

    def test_unknown(self):
        labels=["loss","bounded","gain","loss","unresolved","unstable"]
        z=[dict(label1=t,prediction=p,stable=int(t!="unstable"),batch="1",sites=1,error=.2)
           for t,p in zip(labels,(2,2,-1,1,2,2))]
        q=evaluate(z,1)
        self.assertEqual((q["hit"],q["miss"],q["false"],q["unresolved"]),(1,1,1,2))
        self.assertEqual((q["determinate"],q["stable"],q["errors"]),(4,5,2))
