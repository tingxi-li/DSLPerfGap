"""The A100 source ledger uses a stable path when identical files occur twice."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import audit


class ProtocolPaths(TestCase):
    def setUp(self):
        self.addCleanup(audit.source.cache_clear)
        self.addCleanup(audit.sha.cache_clear)

    def test_duplicate_assets_follow_the_published_ledger(self):
        digest = sha256(b"release").hexdigest()
        with TemporaryDirectory() as tmp:
            here = Path(tmp) / "merge"
            copies = here / "provenance"
            for i in (0, 2, 1):
                d = copies / f"residency{i}"
                d.mkdir(parents=True)
                for name in ("residency.py", "residency_driver.py"):
                    (d / name).write_bytes(b"release")
            with patch.object(audit, "HERE", here):
                for name in ("residency.py", "residency_driver.py"):
                    found = audit.source.__wrapped__(name, digest)
                    self.assertEqual(found, copies / "residency1" / name)
                    (here / name).write_bytes(b"release")
                    self.assertEqual(audit.source.__wrapped__(name, digest), here / name)
                    self.assertIsNone(audit.source.__wrapped__(name, "0" * 64))

