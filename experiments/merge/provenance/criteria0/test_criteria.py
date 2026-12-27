from unittest import TestCase

from .criteria import effect,summarize,cell


class DefinitionTests(TestCase):
    def test_two_maxima(self):
        z=[(3,2,1),(4,1.1,30)]
        r=effect(z,1.2,2)
        self.assertEqual((r["loss"],r["excess"],r["separate"]),(0,1,1))
        self.assertEqual(effect(z,1.2,None)["indices"],"3")
        self.assertEqual(effect(z,1.1,1)["indices"],"")
        self.assertEqual(effect(z+[(2,1.21,2.01)],1.2,2)["indices"],"2")

    def test_joint_limits(self):
        z=dict(index=1,lo1="1.29",lo2="1.32",delta_lo1=10.,delta_lo2=2.,harm2=0,harmed=1)
        self.assertEqual(cell(z,{}),(1,1.29,2.))
        with self.assertRaises(AssertionError):
            cell(dict(z,harm2=1),{})

    def test_frames(self):
        group=[]
        for i,frame in enumerate("AIJ"):
            group.append(dict(url=str(i),repository="example",frame=frame,repeated=int(i>0),ratio=1.2,
                minimum="none",n=1,**effect([(i,1.3,5)],1.2,None)))
        summary={(v["subset"],v["gate"]):v for v in summarize(group)}
        self.assertEqual(summary["inventory","admitted"]["harm"],3)
        self.assertEqual(summary["inventory","admitted"]["repositories"],1)
        self.assertEqual(summary["review","admitted"]["harm"],2)
        self.assertEqual(summary["early","repeated"]["harm"],0)
