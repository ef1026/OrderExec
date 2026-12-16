"""Continue the approved core scope into its fixed supplemental seed queue."""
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
        folder=Path('/proc')/str(pid)
        fields=(folder/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return {'pid':pid,'start_ticks':int(fields[19]),'command':(folder/'cmdline').read_bytes().decode().split('\0')[:-1]}
    except (FileNotFoundError,ProcessLookupError):return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--attempt',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    run,scope,attempt=(p.resolve() for p in (args.run,args.scope,args.attempt))
    sys.path.insert(0,str(run/'retention/source'))
    from plan6_retention import read,sha,new_json,policy
    policy(run)
    source=attempt/'source'
    def verify_sources():
        for name,expected in read(attempt/'source_manifest.json').items():
            if sha(source/name)!=expected:raise ValueError('Core continuation source changed')
    verify_sources()
    tasks=read(scope/'registry.json')
    if len(tasks)!=162:raise ValueError('Wrong core scope')
    owner=read(run/'scheduling/scheduler.lock')
    parent=identity(owner['pid'])
    if not parent or str(scope) not in parent['command'] or str(run) not in parent['command']:
        raise ValueError('Live scheduler does not own this core scope')
    if (attempt/'identity.json').exists():raise FileExistsError('Controller attempt already launched')
    if args.check_only:
        print(json.dumps({'passed':True,'parent':parent,'required_core_groups':162,
            'supplemental_groups':24,'no_new_selection_before_core_complete':True}));return
    new_json(attempt/'identity.json',{'controller':identity(os.getpid()),'parent':parent,
        'scheduler_lock':owner,'scope_registry_sha256':sha(scope/'registry.json'),
        'source_manifest_sha256':sha(attempt/'source_manifest.json'),
        'core_selection_then_supplemental_only':True,'final_stage_still_requires_scoped_implementation':True})
    journal=(attempt/'events.jsonl').open('x')
    def emit(event,**fields):
        row={'event':event,'time_ns':time.time_ns(),**fields}
        journal.write(json.dumps(row)+'\n');journal.flush();print(json.dumps(row),flush=True)
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
    def execute(name,command,affinity=True):
        verify_sources()
        if affinity:command=['taskset','-c','248-251',*command]
        with (attempt/f'{name}_{time.time_ns()}.log').open('x') as log:
            process=subprocess.Popen(command,cwd=run/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
            emit('stage_started',stage=name,pid=process.pid,command=command)
            code=process.wait()
        emit('stage_exited',stage=name,returncode=code)
        if code:raise RuntimeError(f'{name} failed; inspect preserved log')
    last_count,last_retired=None,0.
    emit('waiting_core',expected=162)
    while identity(parent['pid'])==parent:
        count=sum((run/'completed'/f"{t['task_id']}.json").exists() for t in tasks)
        if count!=last_count:emit('core_progress',completed=count,expected=162);last_count=count
        if time.monotonic()-last_retired>=300:
            execute('retire_completed',[sys.executable,str(run/'retention/source/run_with_retention.py'),
                '--run',str(run),'--action','retire-completed'])
            last_retired=time.monotonic()
        time.sleep(30)
    receipt=run/'scheduling'/f"finished_{owner['started_ns']}.json"
    record=read(receipt)
    if (not record['passed'] or record['scope']!='core162' or record['failures']
            or record['completed']!=record['expected'] or record['expected']!=162
            or record['scope_registry_sha256']!=sha(scope/'registry.json')):
        raise ValueError('Core scheduler did not complete successfully')
    emit('core_finished',receipt_sha256=sha(receipt))
    execute('select_core',[sys.executable,str(source/'select_plan6_core.py'),'--run',str(run),'--scope',str(scope),
                          '--selection-source',str(source/'plan6_core_selection.py')])
    selection=read(scope/'selection.json')
    supplemental=scope/'supplemental24_01'
    supplemental.mkdir(exist_ok=False)
    new_json(supplemental/'registry.json',selection['supplemental_registry'])
    new_json(supplemental/'stage.json',{'scope':'supplemental24','selection_path':str(scope/'selection.json'),
        'selection_sha256':sha(scope/'selection.json')})
    runtime=read(scope/read(scope/'runtime.current.json')['filename'])
    runtime['core_registry_sha256']=sha(supplemental/'registry.json')
    new_json(supplemental/'runtime.json',runtime)
    (supplemental/'source').mkdir()
    for name in ('run_plan6.py','run_plan6_core.py'):shutil.copy2(source/name,supplemental/'source'/name)
    new_json(supplemental/'source_manifest.json',{p.name:sha(p) for p in (supplemental/'source').iterdir()})
    execute('supplemental_schedule',[sys.executable,'-u',str(supplemental/'source/run_plan6_core.py'),
        '--run',str(run),'--scope',str(supplemental)],affinity=False)
    receipts=[(p,read(p)) for p in (run/'scheduling').glob('finished_*.json')]
    matches=[p for p,r in receipts if r.get('scope')=='supplemental24' and r.get('passed')
             and r['completed']==r['expected']==24 and not r['failures']
             and r['scope_registry_sha256']==sha(supplemental/'registry.json')]
    if len(matches)!=1:raise ValueError('Supplemental completion receipt missing or ambiguous')
    new_json(attempt/'development_phases_complete.json',{'passed':True,'core_groups':162,'supplemental_groups':24,
        'supplemental_receipt_sha256':sha(matches[0]),'selection_sha256':sha(scope/'selection.json'),
        'final_groups_pending':14,'all_experiments_complete':False})
    emit('development_phases_finished_final_pending')


if __name__=='__main__':main()
