"""Bounded launch admission; deliberately not a full-run storage guarantee."""
import hashlib, json, shutil, time
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent
BASE=ROOT/'development/predict/runs/predict_plan6_20261212_01'
OUT=ROOT/'development/predict/runs/predict_plan6_20261212_02'
GIB=1024**3
assert not OUT.exists()
checks=['memory_predictions_01/complete.json','memory_legacy_01/complete.json','memory_population_01/complete.json','cache_development_verified_01.json']
evidence={}
for name in checks:
 p=BASE/'audit'/name
 assert json.loads(p.read_text())['passed'],name
 evidence[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
p=BASE/'audit/memory_mode_tests_03.txt'
assert 'Ran 63 tests' in p.read_text() and p.read_text().strip().endswith('OK')
evidence[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
free=shutil.disk_usage(ROOT).free
assert free>42*GIB
admission=dict(passed=True,admission_scope='bounded_launch_only',measured_capacity=True,
 preprocessing_decision_resolved=True,preprocessing_rule='plan6_original_exact_zero_unchanged',
 plan_sha256=hashlib.sha256((ROOT/'plan6.md').read_bytes()).hexdigest(),
 prediction_storage='memory',cpu_workers=4,gpu_index=6,gpu_indices=[6,2],gpu_reservation_bytes=8*GIB,
 xgboost_cpu_cuda_context=True,
 task_ram_reservation_bytes={'table':8*GIB,'sequence_or_flat':32*GIB},
 task_write_reservation_bytes={'forest':8*GIB,'other':4*GIB},archive_root=str(OUT),archive_free_floor_bytes=10*GIB,
 final_preparation_reservation_bytes=0,final_cache_reservation_bytes=32*GIB,
 final_preparation_note='Deferred capacity admission: full-run capacity is not available; final cache checks still require 32 GiB plus 10 GiB floor.',
 data1_available_bytes=free,full_run_storage_available=False,full_run_storage_projection_gib=416.4734925114134,
 evidence_sha256=evidence,time_ns=time.time_ns(),retain_all_models=True,delete_existing_data=False)
p=BASE/'scheduling/admission_memory_01.json'
with p.open('x') as f: json.dump(admission,f,indent=2)
print(json.dumps(admission,indent=2))
