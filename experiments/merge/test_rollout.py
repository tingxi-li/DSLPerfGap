from unittest import TestCase

from .rollout_design import COMPARE,SCOPES,selection,sites,audit_batches
from .rollout_report import rows


class FixedCount(TestCase):
    def test_selection(self):
        for key,calls in sites().items():
            plans=selection(calls)
            self.assertEqual(sorted(plans),sorted(SCOPES))
            self.assertTrue(all(x["valid"] for x in calls))
            for a,b in COMPARE:
                self.assertFalse(set(plans[a])&set(plans[b]))
            self.assertEqual(sum(1 for x in calls if x["best"]),len(plans["wide"]))
            self.assertEqual(sorted(plans["wide"]+plans["small"]),plans["both"])
        self.assertEqual(dict(audit_batches()),dict(imagenette=288,rng=36))

    def test_effects(self):
        names={k:100. for k in (*SCOPES,"stock","aa","old")}
        names.update(small=97.,wide=105.,both=102.,early=94.,late=94.5)
        stats=[dict(arm=k,run=r,valid=1,ratio=v/100) for k,v in names.items() for r in range(3)]
        samples={k:[v]*11 for k,v in names.items()}
        raw=[dict(run=r,request=j,samples=samples,inner=1) for r in range(3) for j in range(6)]
        val=list(rows(raw,{},stats,next(iter(sites().values()))))
        self.assertEqual(len(val),16)
        self.assertEqual([v["pp"] for v in val[-4:]],[.5,8.,0.,0.])
        self.assertEqual(val[-3]["material"],"positive")
        self.assertEqual(val[-4]["half_band"],"inside")
        next(x for x in stats if x["arm"]=="aa" and x["run"]==1)["valid"]=0
        self.assertEqual(list(rows(raw,{},stats,next(iter(sites().values()))))[-1]["material"],"invalid")
