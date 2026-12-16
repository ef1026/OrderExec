import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from development.predict.common.plan6_resources import parse_gpu_inventory, process_counters, resource_observations


class ResourceCounters(unittest.TestCase):
    @unittest.skipUnless(os.path.exists("/proc/self/stat"), "server Linux process accounting")
    def test_live_process_and_disappeared_process_are_distinguished(self):
        record = process_counters(os.getpid())
        self.assertGreater(record["rss_bytes"], 0)
        self.assertGreater(record["start_ticks"], 0)
        self.assertGreaterEqual(record["write_bytes"], 0)
        missing = process_counters(999999999)
        self.assertTrue(missing["exited_during_sample"])
        self.assertNotIn("rss_bytes", missing)

    def test_gpu_mebibytes_and_unsupported_utilization_are_explicit(self):
        row = parse_gpu_inventory("6, GPU-test, Example GPU, 123, 73415, 37, N/A\n")[0]
        self.assertEqual(row["used_bytes"], 123*1024**2)
        self.assertEqual(row["compute_utilization_percent"], 37)
        self.assertIsNone(row["memory_utilization_percent"])
        with self.assertRaises(ValueError):
            parse_gpu_inventory("6, GPU-test, missing fields\n")

    @unittest.skipUnless(os.path.exists("/proc/self/stat"), "server Linux process accounting")
    def test_unavailable_io_preserves_rss_and_does_not_abort_observation(self):
        original = Path.read_text
        for error in (PermissionError(13, 'Permission denied'), FileNotFoundError(2, 'Exited during IO read')):
            with self.subTest(error=type(error).__name__):
                def read(path, *args, **kwargs):
                    if path == Path('/proc')/str(os.getpid())/'io':
                        raise error
                    return original(path, *args, **kwargs)
                with patch.object(Path, 'read_text', read), patch(
                        'development.predict.common.plan6_resources.subprocess.run',
                        return_value=SimpleNamespace(stdout='6, GPU-test, Example, 1, 73415, 0, 0\n')):
                    result = resource_observations({'worker': {'process': SimpleNamespace(pid=os.getpid())}})
                worker = result['workers']['worker']
                self.assertGreater(worker['rss_bytes'], 0)
                self.assertEqual(result['worker_rss_sum_bytes'], worker['rss_bytes'])
                self.assertGreater(worker['start_ticks'], 0)
                self.assertIn(type(error).__name__, worker['io_telemetry_error'])
                self.assertIsNone(worker['read_bytes'])
                self.assertIsNone(worker['write_chars'])


if __name__ == "__main__":
    unittest.main()
