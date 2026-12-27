from unittest import TestCase

from .result_index import one_to_one, path


class ReaderIndexTests(TestCase):
    def test_shared_url_has_two_measurements(self):
        rows = [dict(url="duplicate", frame=f, index="1") for f in ("A", "E")]
        with self.assertRaises(AssertionError):
            one_to_one(rows, ("url", "index"))
        self.assertEqual(len(one_to_one(rows, ("frame", "url", "index"))), 2)

    def test_log_paths(self):
        self.assertEqual(path("A", "8", 2), "cohort/8-2.jsonl.gz")
        self.assertEqual(path("E", "20331", 0), "native/20331-0.jsonl.gz")
        self.assertEqual(path("I", "28713", 1), "ggml/28713-1.jsonl.gz")
        self.assertEqual(path("J", "11053", 2), "ort/ort-2.jsonl.gz")
        self.assertEqual(path("M", "4529", 1), "lm/4529-1.jsonl.gz")
