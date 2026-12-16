"""Archive rebuildable legacy per-row tables with immutable statistics and deletion evidence."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import time

from plan6_retention import new_json,read,sha

PROTOCOL='legacy_prediction_statistics_archive_v1'


def reject_readers(entries):
    identities={(e['device'],e['inode']) for e in entries};checked=[];helpers=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.geteuid():continue
            for fd in (p/'fd').iterdir():
                try:s=fd.stat()
                except FileNotFoundError:continue
                if (s.st_dev,s.st_ino) in identities:raise RuntimeError(f'Candidate file currently open: {fd}')
            for line in (p/'maps').read_text().splitlines():
                parts=line.split(maxsplit=5);major,minor=(int(x,16) for x in parts[3].split(':'))
                if (os.makedev(major,minor),int(parts[4])) in identities:
                    raise RuntimeError(f'Candidate file currently mapped: {p.name}')
            checked.append(int(p.name))
        except (FileNotFoundError,ProcessLookupError):continue
        except PermissionError:
            name=(p/'comm').read_text().strip()
            if name not in ('sshd','(sd-pam)'):raise
            helpers.append({'pid':int(p.name),'comm':name})
    return {'own_processes_checked':checked,'excluded_session_helpers':helpers,'other_uninspectable_own_processes':0}


def verify_protected(protected):
    for name,expected in protected.items():
        if sha(name)!=expected:raise ValueError('Protected dependency changed: '+name)


def prepare(root,audit,probe,review,output):
    a,p,d=read(audit/'complete.json'),read(probe/'complete.json'),read(review)
    if (not a['passed'] or a['models']!=96 or not p['passed'] or len(p['cases'])!=192
            or not p['exact_original_bytes'] or not d['passed'] or d['unresolved_current_dependencies']):
        raise ValueError('Statistics, reconstruction or dependency prerequisites incomplete')
    if sha(audit/'tables.jsonl')!=a['tables_sha256']:raise ValueError('Audited table inventory changed')
    if sha(root/'development/maintenance/reconstruct_legacy_prediction.py')!=p['source_sha256']:
        raise ValueError('Verified reconstruction code changed')
    shared=root/'development/predict/runs/shared/decoupled_20261205_03'
    models=read(shared/'models_frozen.json')['models']
    if len(models)!=96:raise ValueError('Historical model inventory changed')
    if sha(shared/'models_frozen.json')!=a['source_models_frozen_sha256']:raise ValueError('Audited model inventory changed')
    protected=dict(a['protected_sha256']);protected.update(d['source_sha256'])
    protected[str(shared/'models_frozen.json')]=a['source_models_frozen_sha256']
    protected.update({str(path):sha(path) for path in (audit/'complete.json',audit/'tables.jsonl',probe/'complete.json',review)})
    for manifest in (shared/'datasets').glob('*/*/manifest.json'):
        m=read(manifest);protected[str(manifest)]=sha(manifest)
        protected.update({str(manifest.parent/name):h for name,h in m['files_sha256'].items()})
        protected.update({str(manifest.parent/'days'/f"{day['day']}.npz"):day['source_sha256'] for day in m['days']})
    protected[str(root/'development/maintenance/reconstruct_legacy_prediction.py')]=p['source_sha256']
    # Freeze the loader and its local dependencies used by the successful replay.
    for path in (root/'development/predict/common').glob('*.py'):
        if not path.name.startswith('plan6_'):protected[str(path)]=sha(path)
    for method in ('ridge','mlp'):
        path=root/'development/predict/method'/method/'model.py';protected[str(path)]=sha(path)
    audited={row['path']:row for row in map(json.loads,(audit/'tables.jsonl').read_text().splitlines())}
    if len(audited)!=a['tables_verified']:raise ValueError('Duplicate or incomplete audited rows')
    cases={(row['model'],row['split']):row for row in p['cases']}
    if len(cases)!=192:raise ValueError('Duplicate reconstruction cases')
    entries,folders,seen=[],{},set()
    for model in models:
        model_path=root/model['path']
        if sha(model_path/'complete.json')!=model['complete_sha256']:raise ValueError('Source model changed')
        for split in ('model_validation','final_evaluation'):
            folder=model_path/'predictions'/split;m=read(folder/'complete.json');days=sorted(m['predictions'],key=lambda row:row['day'])
            case=cases[(str(model_path),split)]
            if case['day']!=days[1]['day'] or case['sha256']!=days[1]['sha256']:raise ValueError('Reconstruction identity mismatch')
            folders[str(folder)]={'original_complete_sha256':sha(folder/'complete.json'),'kept_day':days[0]['day']}
            for item in days:
                path=folder/f"{item['day']}.parquet";row=audited[str(path)];seen.add(str(path));keep=item['day']==days[0]['day']
                if (not re.fullmatch(r'\d{4}-\d{2}-\d{2}\.parquet',path.name) or path.is_symlink() or path.resolve()!=path
                        or row['keep_reproduction_sample']!=keep or row['sha256']!=item['sha256']
                        or not row['daily_statistics_verified'] or row['rows']!=item['rows']):
                    raise ValueError('Unregistered or unaudited deletion target')
                s=path.stat()
                if not stat.S_ISREG(s.st_mode) or s.st_uid!=os.geteuid() or s.st_size!=row['bytes'] or sha(path)!=row['sha256']:
                    raise ValueError('Current prediction file changed after audit')
                if keep:protected[str(path)]=row['sha256']
                else:entries.append({**row,'device':s.st_dev,'inode':s.st_ino,'allocated_bytes':s.st_blocks*512,'links':s.st_nlink})
    if seen!=set(audited):raise ValueError('Unexpected extra audited prediction identities')
    verify_protected(protected)
    active=reject_readers(entries)
    value={'protocol':PROTOCOL,'entries':entries,'protected_sha256':protected,'folders':folders,
        'statistics_audit_sha256':sha(audit/'complete.json'),'reconstruction_probe_sha256':sha(probe/'complete.json'),
        'dependency_review_sha256':sha(review),'source_sha256':sha(__file__),'process_check':active,
        'original_manifests_unchanged':True,'old_full_file_audit_requires_explicit_reconstruction':True,
        'reconstruction_script':str(root/'development/maintenance/reconstruct_legacy_prediction.py'),
        'reconstruction_python':p['python_executable'],'root':str(root),'time_ns':time.time_ns()}
    output.mkdir(parents=True,exist_ok=False);new_json(output/'intent.json',value)
    new_json(output/'authorization.json',{'protocol':PROTOCOL,'intent_sha256':sha(output/'intent.json')})
    return value


def retire(output):
    output=Path(output);intent=read(output/'intent.json')
    if intent['protocol']!=PROTOCOL or intent['source_sha256']!=sha(__file__):raise ValueError('Archive protocol/source changed')
    if read(output/'authorization.json')!={'protocol':PROTOCOL,'intent_sha256':sha(output/'intent.json')}:
        raise ValueError('Archive intent changed after authorization')
    lock=(output/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        verify_protected(intent['protected_sha256'])
        entries={e['path']:e for e in intent['entries']}
        if len(entries)!=len(intent['entries']) or set(entries)&set(intent['protected_sha256']):
            raise ValueError('Duplicate or protected deletion target')
        events=[json.loads(line) for p in sorted(output.glob('operations_*.jsonl')) for line in p.read_text().splitlines()]
        authorized={e['path'] for e in events if e['event']=='delete_intent'}
        removed={e['path']:e for e in events if e['event']=='deleted'}
        if (set(removed)-authorized or authorized-set(entries)
                or any(e['event'] not in ('delete_intent','deleted') for e in events)
                or sum(e['event']=='deleted' for e in events)!=len(removed)):
            raise ValueError('Invalid archive journal')
        remaining=[]
        for name,e in entries.items():
            path=Path(name)
            if path.exists():
                s=path.stat()
                if name in removed or path.is_symlink() or (s.st_dev,s.st_ino,s.st_size)!=(e['device'],e['inode'],e['bytes']) or sha(path)!=e['sha256']:
                    raise ValueError('Deletion target changed or reappeared: '+name)
                remaining.append(e)
            elif name not in authorized:raise ValueError('Missing table without deletion intent: '+name)
        complete=output/'complete.json'
        if complete.exists():
            result=read(complete)
            if (remaining or set(removed)!=set(entries) or result['intent_sha256']!=sha(output/'intent.json')
                    or result['retired_tables']!=len(entries)
                    or result['journal_sha256']!={p.name:sha(p) for p in sorted(output.glob('operations_*.jsonl'))}):
                raise ValueError('Completed archive no longer verifies')
        else:
            active=reject_readers(remaining);new_json(output/f'process_check_{time.time_ns()}.json',active)
        for name,record in intent['folders'].items():
            marker=Path(name)/'storage_archive.json'
            value={'protocol':PROTOCOL,'archive_intent':str(output/'intent.json'),'archive_intent_sha256':sha(output/'intent.json'),
                   **record,'storage_state':'row_tables_retired_or_retiring','statistics_and_first_day_retained':True,
                   'original_full_file_audit_requires_reconstruction':True,'archive_completion':str(output/'complete.json')}
            if marker.exists():
                if read(marker)!=value:raise ValueError('Archive marker changed')
            elif complete.exists():raise ValueError('Completed archive marker missing')
            else:new_json(marker,value)
        if complete.exists():return result
        with (output/f'operations_{time.time_ns()}.jsonl').open('x') as journal:
            def emit(event):
                journal.write(json.dumps({**event,'time_ns':time.time_ns()})+'\n');journal.flush();os.fsync(journal.fileno())
            for name,e in entries.items():
                if name in removed:continue
                path=Path(name)
                if not path.exists():
                    emit({'event':'deleted','path':name,'recovered_after_intent':True,'released_allocated_bytes':0,
                          'allocated_release_unobserved_after_interruption':True});continue
                s=path.stat()
                if path.is_symlink() or (s.st_dev,s.st_ino,s.st_size)!=(e['device'],e['inode'],e['bytes']) or sha(path)!=e['sha256']:
                    raise ValueError('Deletion target changed immediately before removal')
                emit({'event':'delete_intent','path':name,'sha256':e['sha256'],'inode':s.st_ino,'bytes':s.st_size})
                path.unlink()
                emit({'event':'deleted','path':name,'sha256':e['sha256'],
                      'released_allocated_bytes':s.st_blocks*512 if s.st_nlink==1 else 0})
        verify_protected(intent['protected_sha256'])
        if any(Path(name).exists() for name in entries):raise ValueError('Retirement incomplete')
        events=[json.loads(line) for p in sorted(output.glob('operations_*.jsonl')) for line in p.read_text().splitlines()]
        deleted=[e for e in events if e['event']=='deleted']
        if len(deleted)!=len(entries) or {e['path'] for e in deleted}!=set(entries):raise ValueError('Deletion journal coverage mismatch')
        result={'passed':True,'protocol':PROTOCOL,'intent_sha256':sha(output/'intent.json'),'retired_tables':len(entries),
            'retired_logical_bytes':sum(e['bytes'] for e in entries.values()),
            'observed_released_allocated_bytes':sum(e['released_allocated_bytes'] for e in deleted),
            'unobserved_release_after_interruption':sum(e.get('allocated_release_unobserved_after_interruption',False) for e in deleted),
            'statistics_and_protected_sources_verified':len(intent['protected_sha256']),
            'original_manifests_unchanged':True,'all_per_row_tables_available':False,'explicit_reconstruction_required':True,
            'journal_sha256':{p.name:sha(p) for p in sorted(output.glob('operations_*.jsonl'))}}
        if (output/'complete.json').exists():
            if read(output/'complete.json')!=result:raise ValueError('Completed archive record differs')
        else:new_json(output/'complete.json',result)
        return result
    except Exception as error:
        new_json(output/f'failure_{time.time_ns()}.json',{'error':repr(error),'original_manifests_not_modified':True});raise
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','audit','probe','review','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();values={n:getattr(args,n).resolve() for n in ('root','audit','probe','review','output')}
    if not (values['output']/'intent.json').exists():prepare(**values)
    print(json.dumps(retire(values['output'])),flush=True)


if __name__=='__main__':main()
