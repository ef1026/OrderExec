"""Replace only idle downstream controllers after the replay equality probe."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent
RUN=ROOT/'development/predict/runs/predict_plan6_20261212_02'
SCOPE=RUN/'scopes/core162_01'
FINAL=SCOPE/'final14_01'
ATTEMPT=FINAL/'continuation_02'
REPORT=SCOPE/'report_continuation_04'
LEDGER=SCOPE/'reference_cache_handoff_01'
PY=sys.executable


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2);stream.flush();os.fsync(stream.fileno())
def identity(pid):
    try:
        p=Path('/proc')/str(pid);f=(p/'stat').read_text().rsplit(')',1)[1].split()
        if f[0]=='Z':return None
        return {'pid':pid,'start_ticks':int(f[19]),'command':(p/'cmdline').read_bytes().decode().split('\0')[:-1]}
    except (FileNotFoundError,ProcessLookupError):return None
def children(pid):
    return [v for p in (Path('/proc')/str(pid)/'task').glob('*/children') for v in p.read_text().split()]


def main():
    LEDGER.mkdir();shutil.copy2(__file__,LEDGER/'handoff.py')
    probe=SCOPE/'reference_cache_probe_01/complete.json'
    assert read(probe)['passed'] and read(probe)['common_sample_comparisons_and_summaries_exact']
    assert not (FINAL/'registry.json').exists() and not (FINAL/'computational_phases_complete.json').exists()
    old=[(SCOPE/'report_continuation_03/identity.json',SCOPE/'report_continuation_03/events.jsonl','waiting_final_computation'),
         (FINAL/'controller.identity.json',FINAL/'controller.events.jsonl','waiting_all_development')]
    for path,events,expected in old:
        owner=read(path)['controller']
        assert identity(owner['pid'])==owner and not children(owner['pid'])
        assert read_lines(events)[-1]['event']==expected
    new_manifest=ATTEMPT/'source_manifest.json'
    for name,expected in read(new_manifest).items():assert sha(ATTEMPT/'source'/name)==expected
    write(LEDGER/'intent.json',{'reason':'Validated bounded model reuse for unchanged historical replay',
        'old_owners':[read(p)['controller'] for p,_,_ in old],
        'old_identity_hashes':{str(p):sha(p) for p,_,_ in old},'probe_sha256':sha(probe),
        'new_controller_manifest_sha256':sha(new_manifest),'formal_training_not_stopped':True})
    for path,events,expected in old:
        owner=read(path)['controller']
        assert identity(owner['pid'])==owner and not children(owner['pid'])
        assert read_lines(events)[-1]['event']==expected
        os.kill(owner['pid'],signal.SIGTERM)
        for _ in range(50):
            if identity(owner['pid'])!=owner:break
            time.sleep(.1)
        assert identity(owner['pid'])!=owner
    write(LEDGER/'old_waiters_stopped.json',{'passed':True,'time_ns':time.time_ns()})
    env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
    command=[PY,'-u',str(ATTEMPT/'source/continue_plan6_final.py'),'--run',str(RUN),
        '--core-scope',str(SCOPE),'--final-scope',str(FINAL),'--attempt',str(ATTEMPT),
        '--reference-cache-tools',str(SCOPE/'reference_cache_tools_01')]
    with (ATTEMPT/'stdout.log').open('x') as log:
        final=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(100):
        if (ATTEMPT/'controller.identity.json').exists():break
        if final.poll() is not None:raise RuntimeError('Replacement final controller exited')
        time.sleep(.2)
    assert read(ATTEMPT/'controller.identity.json')['controller']==identity(final.pid)
    REPORT.mkdir();(REPORT/'source').mkdir()
    shutil.copy2(ATTEMPT/'source/continue_plan6_report.py',REPORT/'source/continue_plan6_report.py')
    command=[PY,'-u',str(REPORT/'source/continue_plan6_report.py'),'--run',str(RUN),
        '--scope',str(SCOPE),'--attempt',str(REPORT),'--final-controller-identity',str(ATTEMPT/'controller.identity.json')]
    check=subprocess.run([*command,'--check-only'],env=env,capture_output=True,text=True)
    (REPORT/'preflight.stdout').write_text(check.stdout);(REPORT/'preflight.stderr').write_text(check.stderr)
    check.check_returncode()
    with (REPORT/'stdout.log').open('x') as log:
        report=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(100):
        if (REPORT/'identity.json').exists():break
        if report.poll() is not None:raise RuntimeError('Replacement report controller exited')
        time.sleep(.2)
    assert read(REPORT/'identity.json')['controller']==identity(report.pid)
    write(LEDGER/'complete.json',{'passed':True,'new_final':identity(final.pid),'new_report':identity(report.pid),
        'intent_sha256':sha(LEDGER/'intent.json'),'scientific_dispatch_manifest_sha256':sha(FINAL/'source_manifest.json'),
        'core_controller_unchanged':identity(3276174)==read(SCOPE/'continuation_01/identity.json')['controller']})
    print(read(LEDGER/'complete.json'),flush=True)


def read_lines(path):return [json.loads(line) for line in path.read_text().splitlines()]


if __name__=='__main__':
    try:main()
    except Exception as error:
        if LEDGER.exists():write(LEDGER/f'failure_{time.time_ns()}.json',{'error':repr(error)})
        raise
