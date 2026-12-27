from unittest import TestCase

from .submit_report import parse,effect
from .submit_design import cases,command
from .submit_build import SPECIAL
from .topk_report import FMT
from .topk_design import native_cases


class Monitor(TestCase):
    def test_menu_and_order(self):
        seeds=set()
        for r in range(3):
            ops=list(cases(r))
            self.assertEqual(len(ops),32)
            for o in ops:
                self.assertEqual(native_cases()[o["n"],o["m"],o["k"]],1)
            for j in range(8):
                a=[q for q in ops if q["j"]==j]
                self.assertEqual(len(set(c["seed"] for c in a)),1)
                self.assertNotIn(a[0]["seed"],seeds)
                seeds.add(a[0]["seed"])
                self.assertEqual({(q["side"],q["within"]) for q in a},
                                 {(a,b) for a in ("old","new") for b in (0,1)})

    def test_decomposition(self):
        # Keep exact project totals and count only calls after capture as reuse.
        a,b=cases(0,True)
        self.assertEqual(a["side"],"old")
        params="type=f32,ne=[2048,2,1,1],k=16,ties=0"
        fields=dict(op_name="TOP_K",op_params=params,supported="1",passed="1",backend_name="CUDA0",
                    test_mode="perf",time_us="250.0",n_runs="4096")
        line="INSERT INTO test_backend_ops ("+", ".join(FMT)+") VALUES ("+", ".join(
            "'"+fields.get(col,"")+"'" for col in FMT)+");"
        msg=["MERGE row 108","MERGE row 990"]
        for j,(cap,launch) in enumerate(((0,0),(1,1),(0,1),(0,1))):
            msg.append(f"MERGE timed 1024 {j} {cap} {launch} 256000")
        msg.extend(f"MERGE extra 1024 {i} 0 1 225280" for i in range(SPECIAL))
        raw=lambda x:dict(**x,returncode=0,cmd=command(x),wall=2.0,stdout=line,stderr="\n".join(msg))
        old,_,_=parse(raw(a))
        new,_,_=parse(raw(b))
        self.assertEqual((old["replay_share"],old["timed"],old["extra"]),(.5,250.,220.))
        self.assertEqual(effect(old,new)["ratio"],1.)
        bad=raw(a)
        bad["stdout"]=line.replace("4096","4095")
        with self.assertRaises(AssertionError):
            parse(bad)
        new["fingerprint"]="changed"
        with self.assertRaises(AssertionError):
            effect(old,new)
