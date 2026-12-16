"""Publish a separate current-storage view after authorized candidate retirement."""
import argparse
from pathlib import Path
import sys

from plan6_retention import checked_file,new_json,read,release_record,sha
from plan6_final_retention import final_partition,validate_record


def current_index(original,authorized):
    result={}
    for name,item in original.items():
        path=Path(name)
        if path.exists():
            checked_file(path,item);status='retained'
        else:
            proof=authorized.get(name)
            if proof is None or any(proof[k]!=item[k] for k in ('bytes','sha256')):
                raise ValueError('Missing artifact without matching retirement authorization: '+name)
            status='authorized_checkpoint_retirement'
        result[name]={**item,'retained_at_export':item['retained'],'retained':path.exists(),
            'current_status':status,'retirement_authorization':authorized.get(name,{}).get('authorization')}
    if set(authorized)-set(original):raise ValueError('Retirement inventory contains artifacts absent from the report')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','scope','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run,scope,output=(getattr(args,n).resolve() for n in ('run','scope','output'))
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize
    runner,strict,context=initialize(run)
    export=scope/'results_01/complete.json';record=read(export)
    if not record['passed'] or len(record['all_completed_receipts'])!=200:raise ValueError('Complete report required')
    final_folder=scope/'final_weight_retention_01';final=validate_record(final_folder)
    done=read(final_folder/'complete.json')
    if not done['passed'] or done['authorization_sha256']!=sha(final_folder/'authorization.json'):
        raise ValueError('Final retirement has not completed')
    previous=runner.verify_partition
    runner.verify_partition=lambda p,identity=None:final_partition(run,p,previous,final,identity)
    authorized={};tasks=[]
    def add(folder,spec,authorization):
        for name,item in spec['removed'].items():
            authorized[str(folder/spec['attempt']/name)]={**item,'authorization':str(authorization)}
    for key,expected in record['all_completed_receipts'].items():
        receipt=run/'completed'/f'{key}.json'
        if sha(receipt)!=expected:raise ValueError('Original task receipt changed')
        task=read(receipt)['task'];tasks.append(task)
        if not runner.validate_completed(run,context,task):raise ValueError('Retained task evidence incomplete')
        if task['fold']!='final':
            auth=run/'retention/tasks'/key/'authorization.json';release=release_record(run,key)
            if release is None or not (auth.parent/'complete.json').exists():raise ValueError('Development retirement incomplete')
            for relative,spec in release['members'].items():add(run/relative,spec,auth)
    for relative,spec in final['members'].items():add(run/'models'/relative,spec,final_folder/'authorization.json')
    source=scope/'results_01/artifact_index.json'
    checked_file(source,record['files'][source.name])
    items=current_index(read(source),authorized)
    if any(Path(name).exists() for name in authorized):raise ValueError('A candidate checkpoint is still retained')
    if sum(t['fold']=='final' for t in tasks)!=14:raise ValueError('Incorrect final coverage')
    output.mkdir(parents=True,exist_ok=False);new_json(output/'artifact_index.json',items)
    new_json(output/'complete.json',{'passed':True,'source_sha256':sha(__file__),'groups':200,
        'development_groups':186,'final_groups':14,'original_result_export_sha256':sha(export),
        'original_artifact_index_sha256':sha(source),'current_artifact_index_sha256':sha(output/'artifact_index.json'),
        'candidate_checkpoint_loadable':False,'retained_evaluation_evidence_verified':True,
        'authorized_retired_checkpoints':len(authorized),'retired_logical_bytes':sum(x['bytes'] for x in authorized.values()),
        'retained_logical_bytes':sum(x['bytes'] for x in items.values() if x['retained']),
        'original_manifests_and_report_snapshot_unchanged':True})
    print(read(output/'complete.json'),flush=True)


if __name__=='__main__':main()
