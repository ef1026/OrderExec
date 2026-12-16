"""Plan8 §13.7. Every destructive fixture lives under its own disposable root."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import polars as pl

from development.execution.common.partitions import publish, verify, write
from development.execution.common.plan8_registry import read, sha


def produce(folder):
    pl.DataFrame({"parent_id": ["p"], "value": [9]}).write_parquet(folder/"parents.parquet")
    return {"rows": 1}


class PartitionsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"smoke"
        self.key = "daily/execution_validation/IM/2025-10-10/batch_0001"
        self.inputs = dict(source="mlp", predictor_seed=0, policy_seed=1, variant="full", fill="queue")

    def test_exclusive_atomic_write_and_reuse(self):
        ready, stop = Event(), Event()

        def slow(folder):
            ready.set()
            self.assertTrue(stop.wait(10))
            return produce(folder)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(publish, self.root, self.key, self.inputs, slow)
            self.assertTrue(ready.wait(10))
            try:
                with self.assertRaises(BlockingIOError):
                    publish(self.root, self.key, self.inputs, produce)
                with self.assertRaises(ValueError):
                    verify(self.root, self.key)
            finally:
                stop.set()
            receipt = future.result()
        self.assertEqual(receipt["files"]["parents.parquet"]["rows"], 1)
        self.assertEqual(receipt, publish(self.root, self.key, self.inputs, self.fail))
        self.assertEqual(receipt, verify(self.root, self.key, self.inputs))
        path = self.root/self.key/"complete.json"
        with self.assertRaises(FileExistsError):
            write(path, {})
        self.assertEqual(receipt, read(path))
        with self.assertRaises(ValueError):
            write(self.root/"invalid.json", {"x": float("nan")})
        self.assertFalse((self.root/"invalid.json").exists())

    def test_recovery_after_exception_and_process_exit(self):
        def broken(folder):
            (folder/"partial").write_text("interrupted")
            raise RuntimeError("test interruption")

        with self.assertRaisesRegex(RuntimeError, "test interruption"):
            publish(self.root, self.key, self.inputs, broken)
        with self.assertRaises(ValueError):
            verify(self.root, self.key)
        script = """
from development.execution.common.partitions import publish
from pathlib import Path
import os, sys
def crash(folder):
    (folder/'partial').write_text('abrupt')
    os._exit(19)
publish(Path(sys.argv[1]), sys.argv[2], {}, crash)
"""
        result = subprocess.run([sys.executable, "-B", "-c", script, str(self.root), self.key])
        self.assertEqual(result.returncode, 19)
        receipt = publish(self.root, self.key, self.inputs, produce)
        self.assertEqual(receipt["attempt"], "attempt_003")
        evidence = self.root/"audit"/"failed"/receipt["task_id"]
        self.assertEqual((evidence/"attempt_001"/self.key/"partial").read_text(), "interrupted")
        self.assertEqual((evidence/"attempt_002"/self.key/"partial").read_text(), "abrupt")
        with self.assertRaises(ValueError):
            verify(self.root, f"audit/failed/{receipt['task_id']}/attempt_001/{self.key}")

    def test_damaged_upstream_invalidates_only_dependent_results(self):
        dependency = "fit/shared/discrete_dp"
        independent = "cache/model/IM/2025-07-01"
        for key in (dependency, independent):
            publish(self.root, key, {}, produce)
        stable = sha(self.root/independent/"complete.json")
        receipt = self.root/dependency/"complete.json"
        inputs = dict(self.inputs, upstream={dependency: sha(receipt)})
        publish(self.root, self.key, inputs, produce)
        (receipt.parent/"parents.parquet").write_bytes(b"cut")
        with self.assertRaises(ValueError):
            verify(self.root, dependency)
        publish(self.root, dependency, {}, produce)
        with self.assertRaisesRegex(ValueError, "upstream"):
            verify(self.root, self.key)
        inputs["upstream"][dependency] = sha(receipt)
        self.assertEqual(publish(self.root, self.key, inputs, produce)["attempt"], "attempt_002")
        verify(self.root, independent)
        self.assertEqual(stable, sha(self.root/independent/"complete.json"))

    def test_reject_wrong_identities_and_missing_receipt(self):
        receipt = publish(self.root, self.key, self.inputs, produce)
        for field, value in dict(source="oracle", predictor_seed=1, policy_seed=0,
                                variant="short", fill="cross", historical=True).items():
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                publish(self.root, self.key, {**self.inputs, field: value}, produce)
        self.assertEqual(verify(self.root, self.key), receipt)
        (self.root/self.key/"complete.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing receipt"):
            verify(self.root, self.key)
        self.assertEqual(publish(self.root, self.key, self.inputs, produce)["attempt"], "attempt_002")
        for key in ("../unsafe", "absolute/../unsafe", "/absolute", ".", "unsafe//alias"):
            with self.assertRaises(ValueError):
                publish(self.root, key, {}, produce)

    def test_freeze_and_review_protect_only_completed_stages(self):
        fit = "fit/discrete_dp/IM/test"
        publish(self.root, fit, {}, produce)
        write(self.root/"freeze.json", {})
        (self.root/fit/"complete.json").unlink()
        with self.assertRaisesRegex(ValueError, "repair run"):
            publish(self.root, fit, {}, produce)
        validation_cache = "cache/model/IM/2025-10-10"
        publish(self.root, validation_cache, {}, produce)
        (self.root/validation_cache/"complete.json").unlink()
        publish(self.root, validation_cache, {}, produce)
        publish(self.root, self.key, {}, produce)
        (self.root/self.key/"complete.json").unlink()
        publish(self.root, self.key, {}, produce)
        write(self.root/"review.lock.json", {})
        (self.root/validation_cache/"complete.json").unlink()
        with self.assertRaisesRegex(ValueError, "repair run"):
            publish(self.root, validation_cache, {}, produce)
        history_cache = "cache/oracle/IM/2026-01-07"
        publish(self.root, history_cache, {}, produce)
        (self.root/history_cache/"complete.json").unlink()
        publish(self.root, history_cache, {}, produce)
        (self.root/self.key/"complete.json").unlink()
        with self.assertRaisesRegex(ValueError, "repair run"):
            publish(self.root, self.key, {}, produce)
        publish(self.root, "daily/historical_review/IM/2026-01-07/batch_0001", {}, produce)


if __name__ == "__main__":
    unittest.main()
