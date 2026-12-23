import tempfile
import unittest
from pathlib import Path

from scripts.image_proposal import allocation, audit_attempts, verify, write_new


class DraftTests(unittest.TestCase):
    def test_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "draft"
            files = {"a.yaml": b"first"}
            write_new(root, files)
            with self.assertRaises(FileExistsError):
                write_new(root, files)
            (root / "a.yaml").write_bytes(b"other")
            with self.assertRaises(ValueError):
                verify(root, files)

    def test_split(self):
        runners = [allocation(i, n, s) for i in ("img04", "img0891", "pepper")
                   for n in (256, 512) for s in (42, 43, 44)]
        self.assertEqual(runners.count("cai"), 9)
        self.assertEqual(runners.count("he"), 9)
        with self.assertRaises(ValueError):
            audit_attempts([dict(job_id=str(i), runner=r, block="a")
                            for i, r in enumerate(("he", "cai"))], [])

    def test_retry(self):
        row = dict(job_id="x", block="b", runner="he", data_id="y",
                   initial_state_sha256="i", config_sha256="c", data_sha256="d")
        bad = dict(row, status="failed")
        ok = dict(row, status="completed", run_id="z", completed_steps=6000,
                  steps=list(range(0, 6001, 200)), archive_verified=True, replay_verified=True)
        self.assertEqual(audit_attempts([row], [bad])["retry_candidates"], ["x"])
        self.assertFalse(audit_attempts([row], [bad, ok])["retry_candidates"])
        for attempts in ([ok, ok], [dict(ok, steps=[])], [dict(ok, data_sha256="wrong")]):
            with self.assertRaises(ValueError):
                audit_attempts([row], attempts)
