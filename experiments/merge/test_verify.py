from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import verify
from .verify import commands,PARENTS,STAGES


class StageTests(TestCase):
    def test_transitive(self):
        self.assertEqual(list(commands(["submit"])),[["ggml_report"],["topk_report"],["submit_report"]])
        self.assertEqual(list(commands(["topk","submit","ggml"])),list(commands(["submit"])))

    def test_no_silent_replacement_of_stages(self):
        import ast
        module=ast.parse(Path(verify.__file__).read_text())
        for assign in module.body:
            if not isinstance(assign,ast.Assign) or not isinstance(assign.value,ast.Dict):
                continue
            keys=[ast.literal_eval(k) for k in assign.value.keys]
            self.assertEqual(len(keys),len(set(keys)))
        self.assertEqual(list(commands(["index_effect"])),[["index_effect"],["lookup_selection"]])
        self.assertIn(["result_index"],list(commands(["index"])))

    def test_dependencies(self):
        names=list(STAGES)
        for child,deps in PARENTS.items():
            self.assertTrue(all(names.index(parent)<names.index(child) for parent in deps),child)

    def test_stage_order_serial_and_concurrent(self):
        for workers in (1, 4):
            visited = []
            def record(name):
                for parent in PARENTS.get(name, ()):
                    self.assertIn(parent,visited)
                visited.append(name)
            verify.dispatch(STAGES,workers,record)
            self.assertCountEqual(visited,STAGES.keys())
            if workers==1:
                self.assertEqual(visited,list(STAGES))

    def test_independent_stages_can_run_together(self):
        from threading import Barrier
        ready=Barrier(2)
        called=[]
        def run(name):
            if name in ("ggml","ort"):
                ready.wait(5)
            if name=="topk":
                self.assertIn("ggml",called)
            called.append(name)
        verify.dispatch(["topk","ort"],2,run)
        self.assertCountEqual(called,("ggml","topk","ort"))

    def test_failed_parent_blocks_child(self):
        visited=[]
        def fail(k):
            visited.append(k)
            raise ValueError(k)
        with self.assertRaisesRegex(ValueError,"ggml"):
            verify.dispatch(["submit"],3,fail)
        self.assertEqual(visited,["ggml"])
        with self.assertRaisesRegex(ValueError,"positive"):
            verify.dispatch(["submit"],0,fail)

    def test_primary_denominator_does_not_absorb_case_studies(self):
        from .graph_report import COUNTS,GRAPH_COUNTS
        from .model_sensitivity import PRIMARY
        self.assertEqual(set(COUNTS),set(PRIMARY))
        self.assertEqual(sum(COUNTS.values()),281)
        self.assertEqual(GRAPH_COUNTS,{**COUNTS,"vmoba":12,"bnb_scope":54})

    def test_integrity_walk(self):
        with TemporaryDirectory() as name, patch.object(verify,"sources",return_value=()):
            directory=Path(name)
            root=directory/"input"
            nested=root/"a"/"sub"/"job.jsonl.gz"
            nested.parent.mkdir(parents=True)
            nested.write_bytes(b"measurement")
            (root/"tables").mkdir()
            (root/"tables"/"stale.csv").touch()
            (root/"compile.txt").write_bytes(b"build")
            target=directory/"work"
            (target/verify.RESULTS.relative_to(verify.ROOT)).parent.mkdir(parents=True)
            tables=verify.populate(root,target)
            self.assertEqual(list(tables.iterdir()),[])
            stored=tables.parent/nested.relative_to(root)
            self.assertEqual(list(tables.parent.rglob("*.jsonl.gz")),[stored])
            self.assertEqual((tables.parent/"compile.txt").read_bytes(),b"build")
            self.assertEqual(stored.read_bytes(),nested.read_bytes())
            stored.write_bytes(b"isolated")
            self.assertEqual(nested.read_bytes(),b"measurement")
