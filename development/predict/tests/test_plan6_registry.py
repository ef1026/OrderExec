import unittest
from development.predict.common.plan6_registry import (
    registrations, verify_registry, dimensions, task_id, MASKED)


class Plan6RegistryTests(unittest.TestCase):
    def test_coverage_and_supported_objectives(self):
        tasks = registrations()
        self.assertEqual(verify_registry(tasks)["development_groups"], 4299)
        for t in tasks:
            if t["mode"] == "T2":
                self.assertIn(t["family"], MASKED)
        for symbol in ("IM", "ETF"):
            for family in {t["family"] for t in tasks if t["family"] != "ridge"}:
                modes = {t["mode"] for t in tasks if t["symbol"] == symbol and t["family"] == family}
                self.assertTrue({"T0-I", "T1", "T3", "T4"}.issubset(modes))

    def test_equivalent_ablation_reuses_canonical_pack(self):
        tasks = registrations()
        self.assertFalse(any(t["pack"] == "P4-F5" for t in tasks))
        p2 = next(t for t in tasks if t["symbol"] == "IM" and t["family"] == "mlp"
                  and t["pack"] == "P2" and t["mode"] == "T1"
                  and t["window"] == "W0" and t["config"] == "A")
        self.assertEqual(set(p2["queues"]), {"A", "B", "C", "E"})
        self.assertIsNone(p2["lag_ms"])
        self.assertNotEqual(task_id(p2), task_id(dict(p2, window="W1")))
        self.assertNotEqual(task_id(p2), task_id(dict(p2, seed=2 if p2["seed"] == 0 else 0)))

    def test_dimensions_and_no_fake_im_depth(self):
        self.assertEqual([dimensions("IM", p) for p in ("P0", "P1", "P2", "P4", "flat_P2")],
                         [25, 59, 84, 92, 816])
        self.assertEqual([dimensions("ETF", p) for p in ("P0", "P1", "P2", "P3", "P4", "flat_P2")],
                         [65, 99, 124, 138, 146, 712])
        with self.assertRaises(ValueError):
            dimensions("IM", "P3")


if __name__ == "__main__":
    unittest.main()
