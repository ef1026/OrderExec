import os
import unittest

from development.predict.common.plan6_resources import parse_gpu_inventory, process_counters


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


if __name__ == "__main__":
    unittest.main()
