import copy
import json
from pathlib import Path
import tempfile
import unittest

from development.predict.common.plan6_final import final_entries
from development.predict.common.plan6_registry import FAMILIES, SEQUENCE, task_id, dimensions


def final_fixture():
    entries = []
    for symbol in ("IM", "ETF"):
        for family in (*FAMILIES, "ridge"):
            for purpose in (("reference",) if family == "ridge" else ("mean", "quantile")):
                for seed in ((0,) if family == "ridge" else (0, 1, 2)):
                    task = {"symbol": symbol, "family": family, "pack": "P2", "config": "A", "window": "W0",
                            "mode": "T4" if purpose == "quantile" else "T1", "seed": seed, "fold": "final",
                            "lag_ms": None, "sequence": family in SEQUENCE, "purpose": purpose,
                            "input_dim": dimensions(symbol, "P2")}
                    task["task_id"] = task_id(task)
                    entries.append({"task": task})
    return {"development_groups": 4299, "final_groups": entries, "final_periods_used_for_selection": False}


class FinalRegistry(unittest.TestCase):
    def test_complete_registry_and_forbidden_post_selection_axes(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            original = final_fixture()
            path = run/"selection.lock.json"
            path.write_text(json.dumps(original))
            self.assertEqual(len(final_entries(run)), 134)
            changes = [({"pack": "P4", "input_dim": 92, "lag_ms": 500}, "input, sequence or delay"),
                       ({"mode": "T2"}, "unsupported final target"), ({"mode": "T4", "config": "B"}, "unsupported final target")]
            for update, message in changes:
                value = copy.deepcopy(original)
                task = value["final_groups"][0]["task"]  # LightGBM mean, IM.
                task.update(update)
                task["task_id"] = task_id(task)
                path.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, message):
                    final_entries(run)

    def test_missing_seed_or_changed_quantile_route_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            path = run/"selection.lock.json"
            original = final_fixture()
            value = copy.deepcopy(original)
            value["final_groups"].pop()
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "134"):
                final_entries(run)
            value = copy.deepcopy(original)
            task = next(e["task"] for e in value["final_groups"] if e["task"]["purpose"] == "quantile")
            task["config"] = "B"
            task["task_id"] = task_id(task)
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "quantile route"):
                final_entries(run)


if __name__ == "__main__":
    unittest.main()
