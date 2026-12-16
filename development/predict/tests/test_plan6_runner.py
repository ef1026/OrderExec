import json
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from development.predict.common.plan6_registry import registrations
from development.predict.common.plan6_storage import PartitionWriter, digest, json_new
from development.predict.run_plan6 import validate_completed, verify_static, schedule, GIB


class ResumeIntegrity(unittest.TestCase):
    def test_frozen_calendar_or_scale_edit_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            json_new(run/"context.json", {"calendar": ["2024-12-31"]})
            json_new(run/"freeze.complete.json", {"files": {"context.json": digest(run/"context.json")}})
            verify_static(run)
            (run/"context.json").write_text('{"calendar":["2025-01-01"]}')
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                verify_static(run)

    def test_completed_receipt_cannot_hide_modified_model_or_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            task = registrations()[0]
            context = {key: key for key in ("code_hash", "environment_hash", "data_hash", "schema_hash")}
            self.assertFalse(validate_completed(run, context, task))
            models = run/"models"/task["task_id"]
            for stage in ("inner_fit", "outer_refit"):
                for h in range(6):
                    with PartitionWriter(models/stage/f"h{h}", {}, free_floor=0) as writer:
                        json_new(writer.path/"model.json", {"horizon": h})
                        writer.commit()
                with PartitionWriter(models/stage, {}, free_floor=0) as writer:
                    json_new(writer.path/"members.json", {"members": {f"h{h}": {"manifest_sha256": digest(models/stage/f"h{h}/complete.json")} for h in range(6)}})
                    writer.commit()
            prediction = run/"predictions"/task["task_id"]/"outer_eval"/task["symbol"]/"2023-07-03"
            with PartitionWriter(prediction, {}, free_floor=0) as writer:
                json_new(writer.path/"outputs.json", {"mean_ticks": [0]*6})
                writer.commit()
            metrics = run/"metrics"/task["task_id"]/"outer_eval"
            with PartitionWriter(metrics, {"prediction_manifests": {"2023-07-03": digest(prediction/"complete.json")}}, free_floor=0) as writer:
                json_new(writer.path/"summary.json", {"S": 1.})
                writer.commit()
            (run/"completed").mkdir()
            json_new(run/"completed"/f"{task['task_id']}.json", {"task": task, **context,
                "artifacts": {"models": digest(models/"inner_fit/complete.json"), "metrics": digest(metrics/"complete.json")},
                "outer_model_sha256": digest(models/"outer_refit/complete.json")})
            self.assertTrue(validate_completed(run, context, task))
            model = models/"outer_refit/h3/attempt_0001/model.json"
            original = model.read_bytes()
            model.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "integrity"):
                validate_completed(run, context, task)
            model.write_bytes(original)
            (prediction/"attempt_0001/outputs.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "integrity"):
                validate_completed(run, context, task)


class ResourceScheduling(unittest.TestCase):
    def exercise(self, fail_family=None, primary_free=14, archive_free=30, two_gpus=False, xgboost_context=False, shared_gpu=False, core=False, hot_core=False):
        # Fake subprocesses test dispatch only; no fabricated scientific artifacts
        # leave this temporary directory or enter a real experiment registry.
        with tempfile.TemporaryDirectory() as temporary:
            run, archive = Path(temporary).resolve()/"run", Path(temporary).resolve()/"overflow"
            archive.mkdir()
            for name in ("source", "scheduling", "completed", "logs", "models", "predictions", "metrics"):
                (run/name).mkdir(parents=True)
            tasks = registrations()
            families = ("lightgbm", "random_forest", "mlp", "gru") if two_gpus or shared_gpu else ("lightgbm", "random_forest", "mlp")
            if shared_gpu:
                families = (*families, "lstm")
            if xgboost_context:
                families = ("xgboost", "mlp")
            selected = {t["task_id"]: t for t in tasks if t["symbol"] == "IM" and t["family"] in families
                        and t["fold"] == 1 and t["seed"] == 0 and t["config"] == "A" and t["pack"] == "P2"
                        and t["mode"] == ("T3" if xgboost_context and t["family"] == "xgboost" else "T1") and t["window"] == "W0"}
            self.assertEqual(len(selected), len(families))
            for t in tasks:
                if t["task_id"] not in selected:
                    (run/"completed"/f"{t['task_id']}.json").write_text('{}')
            json_new(run/"context.json", {"code_hash": "test"})
            json_new(run/"registry.json", tasks)
            json_new(run/"scheduling/admission.json", {"cpu_workers": 4, "gpu_index": 6, "gpu_indices": [6, 2] if two_gpus else [6], "gpu_reservation_bytes": GIB,
                "xgboost_cpu_cuda_context": xgboost_context,
                "task_ram_reservation_bytes": {"table": 8*GIB, "sequence_or_flat": 32*GIB},
                "task_write_reservation_bytes": {"forest": 16*GIB, "other": 4*GIB},
                "archive_root": str(archive), "archive_free_floor_bytes": 6*GIB})
            policy = None
            scope = None
            if core:
                scope = run/"scopes/core"
                scope.mkdir(parents=True)
                extras = {"lightgbm": {("T0-I","W0"),("T3","W0"),("T4","W0"),("T1","W1"),("T1","W3")},
                          "catboost": {("T0-I","W0"),("T0-J","W0"),("T2","W0")},
                          "mlp": {("T0-I","W0"),("T0-J","W0"),("T2","W0"),("T3","W0"),("T4","W0"),("T1","W1"),("T1","W3")}}
                core_tasks = [t for t in tasks if t['pack']=='P2' and t['config']=='A' and t['seed']==0
                              and (t['mode'],t['window']) in {('T1','W0')}|extras.get(t['family'],set())]
                self.assertEqual(len(core_tasks),162)
                json_new(scope/'registry.json',core_tasks)
                evidence=scope/'test_only_evidence.json'
                json_new(evidence,{'passed':True,'fake_dispatch_test_only':True})
                json_new(scope/'runtime.json',{'original_registry_sha256':digest(run/'registry.json'),
                    'core_registry_sha256':digest(scope/'registry.json'),'gpu_slots_per_device':2,'ram_budget_bytes':128*GIB,
                    'admission_overrides':{'cpu_workers':8,'task_ram_reservation_bytes':{'table':8*GIB,'sequence_or_flat':32*GIB},
                        'task_write_reservation_bytes':{'forest':4*GIB,'other':2*GIB},'final_preparation_reservation_bytes':0},
                    'evidence':[{'path':str(evidence),'sha256':digest(evidence)}]})
            if shared_gpu:
                evidence = run/"scheduling/concurrency_probe.json"
                json_new(evidence, {"passed": True, "fake_dispatch_test_only": True})
                policy = run/"scheduling/runtime_policy.json"
                json_new(policy, {"base_admission_sha256": digest(run/"scheduling/admission.json"),
                    "gpu_slots_per_device": 2, "worker_cpu_affinity": False,
                    "evidence": [{"path": str(evidence), "sha256": digest(evidence)}]})
            launched, devices, running_gpu = [], {}, set()
            peak_gpu = 0

            def launch(arguments, **kwargs):
                nonlocal peak_gpu
                task = selected[arguments[-1]]
                if hot_core and not (scope/'runtime.current.json').exists():
                    changed=json.loads((scope/'runtime.json').read_text())
                    changed['admission_overrides']['cpu_workers']=16
                    changed['gpu_slots_per_device']=4
                    changed['ram_budget_bytes']=224*GIB
                    json_new(scope/'runtime_02.json',changed)
                    json_new(scope/'runtime.current.json',{'filename':'runtime_02.json','sha256':digest(scope/'runtime_02.json')})
                launched.append(task)
                devices[task["family"]] = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
                if kwargs["env"]["CUDA_VISIBLE_DEVICES"]:
                    running_gpu.add(task["task_id"])
                    peak_gpu = max(peak_gpu, len(running_gpu))
                code = 1 if task["family"] == fail_family else 0
                if code == 0:
                    (run/"completed"/f"{task['task_id']}.json").write_text('{}')
                def poll():
                    running_gpu.discard(task["task_id"])
                    return code
                return SimpleNamespace(poll=poll, terminate=lambda: None, wait=lambda: code)

            def disk(path):
                return SimpleNamespace(free=(archive_free if str(path) == str(archive) else primary_free)*GIB)

            with ExitStack() as stack:
                for name, value in (("verify_static", lambda p: None), ("verify_environment", lambda p: None), ("verify_code", lambda p: "test"),
                                    ("resource_observations", lambda active: {"fake_process_test": True}),
                                    ("validate_completed", lambda r, c, t: t["task_id"] not in selected),
                                    ("host_memory", lambda: (512*GIB, 400*GIB)), ("gpu_available", lambda *args: True)):
                    stack.enter_context(patch(f"development.predict.run_plan6.{name}", value))
                stack.enter_context(patch("development.predict.run_plan6.os.cpu_count", return_value=256 if core else 64))
                stack.enter_context(patch("development.predict.run_plan6.os.getloadavg", return_value=(0, 0, 0)))
                stack.enter_context(patch("development.predict.run_plan6.time.sleep", return_value=None))
                stack.enter_context(patch("development.predict.run_plan6.shutil.disk_usage", side_effect=disk))
                stack.enter_context(patch("development.predict.run_plan6.subprocess.Popen", side_effect=launch))
                if core:
                    stack.enter_context(patch("development.predict.run_plan6.os.sched_getaffinity", return_value=set(range(96)), create=True))
                    stack.enter_context(patch("development.predict.run_plan6.shutil.which", return_value='/usr/bin/taskset'))
                if fail_family:
                    with self.assertRaisesRegex(RuntimeError, "coverage incomplete"):
                        schedule(run, runtime_policy=policy)
                else:
                    schedule(run, runtime_policy=policy, core_scope=scope)
            self.assertEqual(len(launched), len(families))
            self.assertFalse((run/"scheduling/scheduler.lock").exists())
            finished = json.loads(next((run/"scheduling").glob("finished_*.json")).read_text())
            finished["test_launch_devices"] = devices
            finished["test_peak_gpu_workers"] = peak_gpu
            if core:
                finished['test_core_updates']=[json.loads(p.read_text()) for p in scope.glob('runtime_applied_*.json')]
            self.assertEqual(finished["passed"], fail_family is None)
            placements = {t["family"]: json.loads((run/"scheduling"/f"placement_{t['task_id']}.json").read_text()) for t in launched}
            return {family: record["root"] == str(run) for family, record in placements.items()}, finished

    def test_active_write_reservations_force_overflow_without_crossing_floor(self):
        locations, result = self.exercise()
        self.assertEqual(locations, {"lightgbm": True, "mlp": False, "random_forest": False})
        self.assertEqual(result["completed"], 4299)

    def test_failure_cannot_be_reported_as_completed_coverage(self):
        _, result = self.exercise(fail_family="mlp")
        self.assertEqual(result["completed"], 4298)
        self.assertEqual(len(result["failures"]), 1)

    def test_unused_overflow_disk_does_not_stop_primary_tasks(self):
        locations, _ = self.exercise(primary_free=100, archive_free=1)
        self.assertTrue(all(locations.values()))

    def test_two_gpu_workers_receive_distinct_physical_devices(self):
        _, result = self.exercise(primary_free=100, two_gpus=True)
        self.assertEqual(result["test_launch_devices"]["gru"], "6")
        self.assertEqual(result["test_launch_devices"]["mlp"], "2")
        self.assertEqual(result["test_launch_devices"]["lightgbm"], "")

    def test_cpu_xgboost_multiclass_reserves_cuda_context_slot(self):
        _, result = self.exercise(primary_free=100, two_gpus=True, xgboost_context=True)
        self.assertEqual(set(result["test_launch_devices"].values()), {"6", "2"})

    def test_verified_policy_allows_two_workers_on_one_gpu(self):
        _, result = self.exercise(primary_free=100, shared_gpu=True)
        self.assertEqual(result["test_launch_devices"]["gru"], "6")
        self.assertEqual(result["test_launch_devices"]["mlp"], "6")
        self.assertEqual(result["test_launch_devices"]["lstm"], "6")
        self.assertEqual(result["test_peak_gpu_workers"], 2)

    def test_core_scope_reports_162_without_claiming_original_coverage(self):
        locations,result=self.exercise(primary_free=100,core=True)
        self.assertTrue(all(locations.values()))
        self.assertEqual(result['completed'],162)
        self.assertEqual(result['expected'],162)
        self.assertEqual(result['scope'],'core162')

    def test_core_live_expansion_preserves_existing_tasks_and_disjoint_slots(self):
        _,result=self.exercise(primary_free=100,core=True,hot_core=True)
        updates=result['test_core_updates']
        self.assertEqual(len(updates),1)
        self.assertTrue(updates[0]['active_tasks_preserved'])
        slots=updates[0]['worker_cpu_slots']
        self.assertEqual(len(slots),20)  # This fixture has one GPU: 16 + 4.
        self.assertEqual(len(set(c for slot in slots for c in slot)),80)
        self.assertEqual(result['completed'],162)


if __name__ == "__main__":
    unittest.main()
