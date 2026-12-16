"""Wait for atomic freeze receipt, then replace this process with the scheduler."""
import os,sys,time
from pathlib import Path
run=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_02'
print('Waiting for completed formal freeze',flush=True)
started=time.monotonic()
while not (run/'freeze.complete.json').exists():
 if time.monotonic()-started>3600:
  raise TimeoutError('Freeze did not complete; no training launched')
 time.sleep(5)
os.chdir(run/'source')
os.environ.update(PYTHONPATH=str(run/'source'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
print('Launching formal development scheduler',flush=True)
os.execv(sys.executable,[sys.executable,'-u','-m','development.predict.run_plan6','schedule','--run',str(run)])
