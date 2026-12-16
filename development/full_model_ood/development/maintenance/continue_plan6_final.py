"""Wait for 186 approved development groups, then run the scoped historical review."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def identity(pid):
    try:
        p=Path('/proc')/str(pid);fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return {'pid':pid,'start_ticks':int(fields[19]),'command':(p/'cmdline').read_bytes().decode().split('\0')[:-1]}
    except (FileNotFoundError,ProcessLookupError):return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--core-scope',type=Path,required=True)
    parser.add_argument('--final-scope',type=Path,required=True)
    parser.add_argument('--attempt',type=Path)
    parser.add_argument('--reference-cache-tools',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    run,core,scope=(p.resolve() for p in (args.run,args.core_scope,args.final_scope))
    attempt=args.attempt.resolve() if args.attempt else scope
    cache_tools=args.reference_cache_tools.resolve() if args.reference_cache_tools else None
    if bool(args.attempt)!=bool(cache_tools):raise ValueError('A cache continuation needs a separate attempt and tested tools')
    sys.path.insert(0,str(run/'retention/source'))
    from plan6_retention import read,sha,new_json,policy
    from run_with_retention import initialize
    runner,strict,context=initialize(run)
    upstream=core/'continuation_01';owner=read(upstream/'identity.json')['controller']
    if identity(owner['pid'])!=owner:raise ValueError('Development continuation is not running')
    def check():
        policy(run);runner.verify_static(run)
        if runner.verify_code(run)!=context['code_hash']:raise ValueError('Scientific source changed')
        for name,expected in read(scope/'source_manifest.json').items():
            if sha(scope/'source'/name)!=expected:raise ValueError('Final continuation source changed')
        if cache_tools:
            tested=read(cache_tools/'complete.json');probe=read(cache_tools.parent/'reference_cache_probe_01/complete.json')
            if (not tested['passed'] or not probe['passed']
                    or tested['source_manifest_sha256']!=sha(cache_tools/'source_manifest.json')
                    or probe['source_manifest_sha256']!=sha(cache_tools/'source_manifest.json')
                    or probe['scientific_code_hash']!=context['code_hash']):
                raise ValueError('Reference cache lacks matching real prediction validation')
            for name,expected in read(cache_tools/'source_manifest.json').items():
                if sha(cache_tools/'source'/name)!=expected:raise ValueError('Tested reference cache changed')
    check()
    if args.check_only:
        print(json.dumps({'passed':True,'upstream_controller':owner,'required_development':186,'final_groups':14}));return
    new_json(attempt/'controller.identity.json',{'controller':identity(os.getpid()),'upstream':owner,
        'upstream_identity_sha256':sha(upstream/'identity.json'),'source_manifest_sha256':sha(scope/'source_manifest.json'),
        'required_development':186,'final_groups':14,'source_code_hash':context['code_hash'],
        'controller_source_sha256':sha(__file__),
        'reference_cache_tools':str(cache_tools) if cache_tools else None,
        'reference_cache_manifest_sha256':sha(cache_tools/'source_manifest.json') if cache_tools else None})
    journal=(attempt/'controller.events.jsonl').open('x')
    def emit(event,**fields):
        row={'event':event,'time_ns':time.time_ns(),**fields};journal.write(json.dumps(row)+'\n');journal.flush()
        print(json.dumps(row),flush=True)
    emit('waiting_all_development',required=186)
    receipt=upstream/'development_phases_complete.json'
    while not receipt.exists():
        if identity(owner['pid'])!=owner:raise RuntimeError('Development controller exited without complete evidence')
        time.sleep(30)
    record=read(receipt)
    if not record['passed'] or record['core_groups']!=162 or record['supplemental_groups']!=24:
        raise ValueError('Invalid development phase receipt')
    if record['selection_sha256']!=sha(core/'selection.json'):raise ValueError('Candidate selection changed')
    check();emit('all_development_finished',receipt_sha256=sha(receipt))
    entry=scope/'source/run_plan6_final_scope.py'
    env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    admission=read(run/'scheduling/admission.json')
    for action in ('prepare','schedule','compare','references','latency'):
        check()
        reserve_ram=(64 if action=='prepare' or (action=='references' and cache_tools) else 32)*1024**3
        reserve_disk=(32 if action=='prepare' else 2)*1024**3
        announced=False
        while True:
            total,available=runner.host_memory()
            gpu_needed=action in ('prepare','references','latency')
            if (available-reserve_ram>=.2*total and shutil.disk_usage(run).free>=10*1024**3+reserve_disk
                    and (not gpu_needed or runner.gpu_available(admission['gpu_index'],admission['gpu_reservation_bytes']))):break
            if not announced:emit('waiting_resources',stage=action);announced=True
            time.sleep(30)
        if action=='schedule':
            runtime=read(core/read(core/'runtime.current.json')['filename'])
            runtime['core_registry_sha256']=sha(scope/'registry.json');new_json(scope/'runtime.json',runtime)
        command=[sys.executable,'-u',str(entry),'--action',action,'--run',str(run),'--scope',str(scope)]
        if action=='references' and cache_tools:
            command=[sys.executable,'-u',str(cache_tools/'source/run_plan6_reference_cache.py'),
                '--run',str(run),'--scope',str(scope),'--tools',str(cache_tools),'--output',str(scope/'reference_cache_01')]
        if action=='prepare':command+=['--core-scope',str(core)]
        if action!='schedule':command=['taskset','-c','248-251',*command]
        with (attempt/f'{action}_{time.time_ns()}.log').open('x') as log:
            process=subprocess.Popen(command,cwd=run/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
            emit('stage_started',stage=action,pid=process.pid,command=command)
            code=process.wait()
        emit('stage_exited',stage=action,returncode=code)
        if code:raise RuntimeError(f'{action} failed; later phases were not started')
        if action=='schedule':
            receipts=[(p,read(p)) for p in (run/'scheduling').glob('finished_*.json')]
            passed=[p for p,r in receipts if r.get('scope')=='final14' and r.get('passed')
                    and r['completed']==r['expected']==14 and not r['failures']
                    and r['scope_registry_sha256']==sha(scope/'registry.json')]
            if len(passed)!=1:raise ValueError('Final scheduler lacks its fourteen-group completion receipt')
    new_json(scope/'computational_phases_complete.json',{'passed':True,'development_groups':186,'final_groups':14,
        'historical_periods':2,'selection_lock_sha256':sha(run/'selection.lock.json'),
        'final_comparison_sha256':sha(run/'metrics/core_final_comparison/complete.json'),
        'legacy_comparison_sha256':sha(run/'metrics/legacy_comparison/complete.json'),
        'latency_sha256':sha(run/'audit/core_latency_complete.json'),'report_and_delivery_pending':True,
        'controller_identity_path':str(attempt/'controller.identity.json'),
        'controller_identity_sha256':sha(attempt/'controller.identity.json'),
        'reference_cache_sha256':sha(scope/'reference_cache_01/complete.json') if cache_tools else None,
        'all_experiments_complete':False,'final_weights_must_remain_until_delivery_checks':True})
    emit('computational_phases_finished_report_pending')


if __name__=='__main__':main()
