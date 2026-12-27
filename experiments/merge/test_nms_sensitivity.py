from unittest import TestCase

from .nms_sensitivity import CONFIGS, FAMILY, paired, results, comparisons, endpoints, direction
from .stats import lower_rank


class DetectionContrasts(TestCase):
    def fixture(self, reject="", active=1, aa=False):
        test = []
        data = []
        for cfg,op,local,full in zip(CONFIGS,(10,20,400),(-.1,-.2,-.08),(-.001,-.004,-.032)):
            for phase in ("head","full"):
                cap = cfg=="limit"
                bad = cap and phase=="full" and reject
                common = dict(model="retina",pr=1704,phase=phase,scope="site" if phase=="head" else "all",
                              config=cfg)
                test.append(dict(**common,decision=bad or ("open" if active else "inactive")))
                for i in range(36):
                    old,x = (1000,full) if phase=="full" else (op,local)
                    data.append(dict(**common,slot=i,image_id=i,run=i%3,active=active,
                                     valid=int(not (bad=="invalid" and i==8)),
                                     aa=(1.008 if cap else .992) if aa else 1,
                                     old_us=old,dup_us=old,ratio=x+1,ratio_dup=x+1,
                                     delta=old*x,delta_dup=old*x))
        return data,test

    def test_paired_reordering(self):
        raw,effects = self.fixture()
        test = list(results(list(paired(raw)),effects))
        self.assertEqual(len(test),8)
        m = {r["metric"]:r for r in test if r["change"]=="limit"}
        for name,x in (("relative",12),("absolute",-28),("scaled",-2.8),("full",-2.8)):
            self.assertAlmostEqual(m[name]["point"],x)
            self.assertEqual(m[name]["robust"],1 if x>0 else -1)
        labels = {r["metric"]:r["label"] for r in comparisons(test)
                  if r["gate"]=="over1" and r["change"]=="limit"}
        self.assertEqual(labels,dict(relative="wrong",absolute="correct",scaled="correct"))
        self.assertEqual(lower_rank(24,FAMILY),3)

    def test_denominator_abstention(self):
        raw,effects = self.fixture()
        for t in raw:
            if t["phase"]=="head" and t["config"]=="limit" and not t["run"]:
                t.update(dup_us=40,ratio_dup=.5,delta_dup=-20)
        test = list(results(list(paired(raw)),effects))
        row, = [t for t in test if t["metric"]=="relative" and t["change"]=="limit"]
        self.assertEqual(row["prediction"],0)
        self.assertEqual(row["robust"],1)
        stats = dict(lo=1.1,hi=3,joint_lo=.5,joint_hi=5)
        self.assertEqual(direction(stats,1),0)
        self.assertEqual(direction(stats,1,False),1)

    def test_gates(self):
        for mask in ("invalid","unstable","inactive","aa_shift"):
            raw,effects = self.fixture(mask if mask in ("invalid","unstable") else "",
                                       int(mask!="inactive"),mask=="aa_shift")
            test = list(results(list(paired(raw)),effects))
            self.assertTrue(all(t["state"]==mask and t["robust"]=="" for t in test if t["change"]=="limit"))
            self.assertTrue(all(t["label"]==mask for t in comparisons(test) if t["change"]=="limit"))
        raw,_ = self.fixture()
        raw[0]["image_id"]=-1
        with self.assertRaises(ValueError):
            list(paired(raw))

    def test_multiple_sites(self):
        def mk(old,r):
            return dict(model="mobile",old_us=old,ratio=1+r,delta=old*r)
        d = endpoints(dict(rpn=mk(10,-.5),roi=mk(90,.1),full=mk(500,.02)),False)
        for k,v in dict(relative=4,absolute=4,scaled=.8,full=2).items():
            self.assertAlmostEqual(d[k],v)
