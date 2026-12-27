"""Check parser, branch definitions and preservation of the original frame."""
from collections import Counter
from itertools import product
import unittest

from .topk_design import grid,native_cases,route,CASES,SAMPLER
from .topk_report import results,FMT,DEPTH
from .topk_build import capped


class TestFullTopK(unittest.TestCase):
    def test_inputs(self):
        records=list(grid())
        self.assertEqual(len(records),DEPTH)
        self.assertEqual(sum(x["original"] for x in records),204)
        self.assertEqual(sum(x["matched"] for x in records),112)
        self.assertEqual(sum(x["control"]>0 for x in records),36)
        self.assertEqual(sum(x["native"] for x in records),44)
        self.assertEqual(sum(x["repo"] for x in records),173)
        self.assertEqual(sum(x["repo"]>0 for x in records),171)
        counts=native_cases()
        self.assertEqual(set(counts),CASES|SAMPLER)
        self.assertEqual(sorted(k for k,c in counts.items() if c==2),[(1000,16,16),(4096,16,16)])
        self.assertEqual(len(native_cases(True)),1)

    def test_boundary(self):
        self.assertEqual(route(1024,108),"bitonic")
        self.assertEqual(route(1024,109),"radix")
        self.assertEqual(route(1024,109,"restore"),"bitonic")
        self.assertEqual(route(1025,109,"restore"),"radix")
        self.assertEqual(route(1025,109,"sort"),"cub")
        self.assertEqual(route(1025,1),"cub")
        self.assertEqual(route(4097,1),"radix")
        self.assertEqual(route(4097,1,"wide"),"cub")
        self.assertEqual(route(4097,2,"wide"),"radix")
        for p in grid():
            n,m=p["n"],p["m"]
            if 1024<n<=4096:
                self.assertEqual(route(n,m,"sort"),route(n,m,"old"))
            if n<=1024:
                self.assertEqual(route(n,m,"restore"),route(n,m,"old"))

    def test_reader(self):
        fields=dict(op_name="TOP_K",op_params="type=f32,ne=[2048,2,1,1],k=16,ties=0",
                    supported="1",passed="1",backend_name="CUDA0",test_mode="perf")
        line="INSERT INTO test_backend_ops ("+", ".join(FMT)+") VALUES ("+", ".join(
            "'"+fields.get(col,"")+"'" for col in FMT)+");"
        out,=results("CREATE TABLE IF NOT EXISTS test_backend_ops (\n"+line)
        self.assertEqual((out["n"],out["m"],out["k"],out["valid"]),(2048,2,16,1))
        self.assertEqual(out["inf"],0)
        exceptional,=results(line.replace("perf","test").replace("ties=0","ties=0,inf=1"))
        self.assertEqual(exceptional["inf"],1)
        with self.assertRaises(AssertionError):
            list(results(line.replace("ties=0","ties=0,inf=2")))
        with self.assertRaises(AssertionError):
            list(results(line.replace("TOP_K","OTHER")))

    def test_limit(self):
        line=b"static const size_t graph_nodes = 8192;"
        self.assertEqual(capped(line*2),line.replace(b"8192",b"1024")+line)
