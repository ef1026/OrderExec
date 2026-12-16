"""Generate the scoped report only after all final computational phases succeed."""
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
    for name in ('run','scope','attempt'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--final-controller-identity',type=Path)
    parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    run,scope,attempt=(getattr(args,n).resolve() for n in ('run','scope','attempt'))
    sys.path.insert(0,str(run/'retention/source'))
    from plan6_retention import read,sha,new_json
    root=Path(read(run/'context.json')['root']);final=scope/'final14_01'
    owner_path=args.final_controller_identity.resolve() if args.final_controller_identity else final/'controller.identity.json'
    owner=read(owner_path)['controller']
    if identity(owner['pid'])!=owner:raise ValueError('Final controller is not live')
    tested=scope/'report_tools_03'
    proof=read(tested/'complete.json')
    if not proof['passed'] or proof['source_manifest_sha256']!=sha(tested/'source_manifest.json'):
        raise ValueError('Report tests do not match the frozen source manifest')
    def check_sources():
        for name,expected in read(tested/'source_manifest.json').items():
            if sha(name)!=expected:raise ValueError('Tested report source changed: '+name)
    check_sources()
    report=root/'development/report/report6.md';results=scope/'results_01';audit=scope/'delivery_audit_01'
    figures=root/'development/report/figures'/f'report6_{run.name}_core162_01'
    if any(p.exists() for p in (report,results,figures,audit)):raise FileExistsError('Report destinations already exist')
    if args.check_only:
        print(json.dumps({'passed':True,'upstream':owner,'report':str(report),'waits_for_computational_phases':True}));return
    new_json(attempt/'identity.json',{'controller':identity(os.getpid()),'upstream':owner,
        'upstream_identity_path':str(owner_path),'upstream_identity_sha256':sha(owner_path),
        'source_sha256':sha(__file__),'tested_report_source_manifest_sha256':sha(tested/'source_manifest.json')})
    journal=(attempt/'events.jsonl').open('x')
    def emit(event,**fields):
        row={'event':event,'time_ns':time.time_ns(),**fields};journal.write(json.dumps(row)+'\n');journal.flush();print(json.dumps(row),flush=True)
    receipt=final/'computational_phases_complete.json';emit('waiting_final_computation')
    while not receipt.exists():
        if identity(owner['pid'])!=owner:raise RuntimeError('Final controller exited without computational completion')
        time.sleep(30)
    done=read(receipt)
    if not done['passed'] or done['development_groups']!=186 or done['final_groups']!=14:
        raise ValueError('Incomplete study computation')
    emit('final_computation_complete',receipt_sha256=sha(receipt))
    env={**os.environ,'PYTHONPATH':str(root),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
         'OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','MPLBACKEND':'Agg'}
    jobs=[('export_plan6_core_results.py',['--run',str(run),'--scope',str(scope),'--output',str(results)]),
          ('render_plan6_core_report.py',['--run',str(run),'--input',str(results),'--report',str(report),'--figures',str(figures)]),
          ('audit_plan6_core_delivery.py',['--run',str(run),'--scope',str(scope),'--input',str(results),
              '--report',str(report),'--figures',str(figures),'--output',str(audit)])]
    for name,extra in jobs:
        check_sources()
        if shutil.disk_usage(run).free<12*1024**3:raise OSError('Reporting requires 2 GiB above the 10 GiB floor')
        command=['taskset','-c','248-251',sys.executable,'-u',str(root/'development/report'/name),*extra]
        with (attempt/(name+'.log')).open('x') as stream:
            process=subprocess.Popen(command,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT)
            emit('stage_started',stage=name,pid=process.pid);code=process.wait()
        emit('stage_exited',stage=name,returncode=code)
        if code:raise RuntimeError('Report stage failed; logs and partial outputs retained: '+name)
    new_json(attempt/'server_report_complete.json',{'passed':True,'report_sha256':sha(report),
        'result_export_sha256':sha(results/'complete.json'),'delivery_audit_sha256':sha(audit/'complete.json'),
        'figure_receipt_sha256':sha(figures/'complete.json'),'local_sync_and_visual_review_pending':True,
        'candidate_weight_lifecycle_review_pending':True,'all_experiments_complete':False})
    emit('server_report_complete_local_delivery_pending')


if __name__=='__main__':main()
