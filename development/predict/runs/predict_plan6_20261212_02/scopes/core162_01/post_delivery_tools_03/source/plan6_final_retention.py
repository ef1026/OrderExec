"""Retire final candidate checkpoints only after audited local report delivery.

This is a separate post-delivery protocol. It never changes the development
retention policy or the original model, metric, report and completion manifests.
"""
import argparse
import fcntl
from pathlib import Path
import sys
import time

from plan6_retention import (WEIGHTS,checked_file,fingerprint,new_json,read,sha,task_is_active)
from retire_legacy_predictions import reject_readers

PROTOCOL='plan6_delivered_final_weights_v1'


def validate_record(folder):
    envelope=read(folder/'authorization.json');record=envelope['record']
    if (fingerprint(record)!=envelope['record_sha256'] or record['protocol']!=PROTOCOL
            or record['source_sha256']!=sha(__file__)):
        raise ValueError('Final retention authorization changed')
    for name,expected in record['protected_sha256'].items():
        if sha(name)!=expected:raise ValueError('Final delivery dependency changed: '+name)
    return record


def final_partition(run,folder,strict,record,identity=None):
    """Opt-in evidence verification, never a promise of checkpoint loadability."""
    run,folder=Path(run).resolve(),Path(folder).absolute()
    try:relative=str(folder.relative_to(run/'models'))
    except ValueError:return strict(folder,identity)
    spec=record['members'].get(relative)
    if spec is None:return strict(folder,identity)
    if sha(folder/'complete.json')!=spec['manifest_sha256']:
        raise ValueError('Final model manifest changed')
    meta=read(folder/'complete.json')
    if identity is not None and meta['identity']!=identity:raise ValueError('Final member identity changed')
    if (meta['attempt']!=spec['attempt'] or Path(meta['attempt']).name!=meta['attempt']
            or set(spec['removed'])!=set(meta['files'])&WEIGHTS or len(spec['removed'])!=1):
        raise ValueError('Final checkpoint inventory changed')
    for name,item in meta['files'].items():
        if Path(name).name!=name:raise ValueError('Invalid artifact filename')
        target=folder/meta['attempt']/name
        if name in spec['removed']:
            if spec['removed'][name]!=item:raise ValueError('Authorized checkpoint fingerprint changed')
            if not target.exists():continue
        checked_file(target,item)
    return meta


def delivery_dependencies(run,scope,delivery):
    """Require the independently recorded local sync and actual visual review."""
    proof=read(delivery);server=scope/'report_continuation_04/server_report_complete.json'
    audit=scope/'delivery_audit_01/complete.json';results=scope/'results_01/complete.json'
    if (not proof['passed'] or proof['development_groups']!=186 or proof['final_groups']!=14
            or proof['server_report_complete_sha256']!=sha(server)
            or proof['delivery_audit_sha256']!=sha(audit) or proof['result_export_sha256']!=sha(results)):
        raise ValueError('Final retention requires complete matching local delivery')
    server_record=read(server)
    for key in ('local_sync','visual_review'):
        path=Path(proof[key+'_path'])
        if sha(path)!=proof[key+'_sha256'] or not read(path)['passed']:
            raise ValueError('Local delivery evidence incomplete: '+key)
        if read(path)['report_sha256']!=server_record['report_sha256']:
            raise ValueError('Local delivery refers to a different report')
    if not read(server)['passed'] or not read(audit)['passed'] or read(audit)['final_groups']!=14:
        raise ValueError('Server report audit incomplete')
    paths=[delivery,server,audit,results,run/'selection.lock.json',scope/'selection.json',
           scope/'final14_01/registry.json',scope/'final14_01/computational_phases_complete.json',
           run/'metrics/core_final_comparison/complete.json',run/'metrics/legacy_comparison/complete.json',
           run/'audit/core_latency_complete.json',Path(proof['local_sync_path']),Path(proof['visual_review_path'])]
    # Completed controllers must have exited: no later replay/latency is queued.
    for name,key in (('final14_01/continuation_02/controller.identity.json','controller'),('report_continuation_04/identity.json','controller')):
        owner=read(scope/name)[key];process=Path('/proc')/str(owner['pid'])
        try:
            fields=(process/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]!='Z' and int(fields[19])==owner['start_ticks']:
                raise RuntimeError('A downstream controller is still active')
        except (FileNotFoundError,ProcessLookupError):pass
    protected={str(path):sha(path) for path in paths}
    for name,item in read(results)['files'].items():
        if Path(name).name!=name:raise ValueError('Invalid report artifact name')
        path=results.parent/name;checked_file(path,item);protected[str(path)]=item['sha256']
    synced=read(Path(proof['local_sync_path']))['server_files_sha256']
    for name,expected in synced.items():
        if sha(name)!=expected:raise ValueError('Locally delivered artifact changed: '+name)
        protected[name]=expected
    for name in ('plan6_retention.py','retire_legacy_predictions.py'):
        path=Path(__file__).parent/name;protected[str(path)]=sha(path)
    return protected


def authorize(run,scope,delivery,folder,runner,context,strict):
    protected=delivery_dependencies(run,scope,delivery)
    tasks=read(scope/'final14_01/registry.json')
    if len(tasks)!=14 or len({t['task_id'] for t in tasks})!=14 or any(t['fold']!='final' for t in tasks):
        raise ValueError('Final retention requires exactly fourteen final tasks')
    if tasks!=[entry['task'] for entry in read(run/'selection.lock.json')['final_groups']]:
        raise ValueError('Final retirement registry differs from selection lock')
    members={};entries=[]
    for task in tasks:
        key=task['task_id']
        if task_is_active(run,key):raise RuntimeError('Final worker still active')
        if not runner.validate_completed(run,context,task):raise ValueError('Final task not strictly complete')
        receipt=run/'completed'/f'{key}.json';protected[str(receipt)]=sha(receipt)
        group=run/'models'/key/'final_fit';meta=strict(group)
        for name in read(group/meta['attempt']/'members.json')['members']:
            if Path(name).name!=name:raise ValueError('Invalid final member name')
            path=group/name;member=strict(path)
            if (path/'writer.json').exists() or not member['reload_exact']:
                raise ValueError('Final member is active or failed reload validation')
            weights={n:s for n,s in member['files'].items() if n in WEIGHTS}
            if len(weights)!=1:raise ValueError('Missing final checkpoint')
            members[str(path.relative_to(run/'models'))]={'attempt':member['attempt'],
                'manifest_sha256':sha(path/'complete.json'),'removed':weights}
            for n in weights:
                target=path/member['attempt']/n;s=target.stat()
                entries.append({'path':str(target),'device':s.st_dev,'inode':s.st_ino})
    active=reject_readers(entries)
    record={'protocol':PROTOCOL,'source_sha256':sha(__file__),'tasks':tasks,'members':members,
        'protected_sha256':protected,'process_check':active,'time_ns':time.time_ns(),
        'prior_report_artifact_index_is_a_pre_retirement_snapshot':True,'checkpoint_loadable_after_retirement':False,
        'reproduction':'Reproduce the fixed configuration in a new run using the frozen source, environment, data, preprocessing, all branch iterations and seeds; compare original per-day statistics and reload probes. Never reseed repeatedly to select a winner.'}
    new_json(folder/'authorization.json',{'record':record,'record_sha256':fingerprint(record)})
    return record


def retire(run,folder,record,strict):
    entries=[]
    for relative,spec in record['members'].items():
        path=run/'models'/relative;final_partition(run,path,strict,record)
        for name in spec['removed']:
            target=path/spec['attempt']/name
            if target.exists():
                s=target.stat();entries.append({'path':str(target),'device':s.st_dev,'inode':s.st_ino})
    if any(task_is_active(run,t['task_id']) for t in record['tasks']):raise RuntimeError('Final worker became active')
    reject_readers(entries)
    for relative,spec in record['members'].items():
        path=run/'models'/relative
        for name,item in spec['removed'].items():
            target=path/spec['attempt']/name
            if target.exists():
                checked_file(target,item)
                new_json(folder/f'delete_intent_{time.time_ns()}.json',{'path':str(target),**item,
                    'authorization_sha256':sha(folder/'authorization.json')})
                target.unlink()
                new_json(folder/f'deleted_{time.time_ns()}.json',{'path':str(target),**item})
        final_partition(run,path,strict,record)
    validate_record(folder)
    result={'passed':True,'protocol':PROTOCOL,'authorization_sha256':sha(folder/'authorization.json'),
        'final_groups':len(record['tasks']),'members':len(record['members']),'checkpoint_loadable':False,
        'released_logical_bytes':sum(s['bytes'] for m in record['members'].values() for s in m['removed'].values()),
        'retained_evaluation_evidence_verified':True,'prior_report_artifact_index_is_a_pre_retirement_snapshot':True}
    if (folder/'complete.json').exists():
        if read(folder/'complete.json')!=result:raise ValueError('Final retirement completion changed')
    else:new_json(folder/'complete.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','scope','delivery'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--action',choices=('retire','verify'),required=True);args=parser.parse_args()
    run,scope,delivery=(getattr(args,n).resolve() for n in ('run','scope','delivery'))
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize
    runner,strict,context=initialize(run);folder=scope/'final_weight_retention_01'
    folder.mkdir(exist_ok=True)
    with (folder/'operation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not (folder/'authorization.json').exists():
                if args.action=='verify':raise ValueError('No final retirement authorization')
                authorize(run,scope,delivery,folder,runner,context,strict)
            record=validate_record(folder)
            if args.action=='retire':retire(run,folder,record,strict)
            old=runner.verify_partition
            runner.verify_partition=lambda p,identity=None:final_partition(run,p,old,record,identity)
            for task in record['tasks']:
                if not runner.validate_completed(run,context,task):raise ValueError('Retained final evidence incomplete')
            new_json(folder/f'verified_{time.time_ns()}.json',{'passed':True,'final_groups':14,
                'checkpoint_loadable':False,'authorization_sha256':sha(folder/'authorization.json')})
            print({'passed':True,'final_groups':14,'checkpoint_loadable':False},flush=True)
        except Exception as error:
            new_json(folder/f'failure_{time.time_ns()}.json',{'error':repr(error)});raise


if __name__=='__main__':main()
