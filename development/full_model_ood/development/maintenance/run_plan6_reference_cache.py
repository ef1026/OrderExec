"""Bounded model reuse for the unchanged, hash-checked historical replay."""
import argparse
from collections import OrderedDict
import gc
import os
from pathlib import Path
import sys
import time

from plan6_retention import read,sha,new_json

GIB=1024**3


def memory_status():
    process={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/self/status').read_text().splitlines()
             if s.startswith(('VmRSS:','VmHWM:'))}
    host={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
          if s.startswith(('MemTotal:','MemAvailable:'))}
    return {**process,**host}


class CachedGroups:
    """Only verified immutable groups are reused; predictions stay in memory."""
    def __init__(self,constructor,allowed,monitor=memory_status,max_groups=7,rss_limit=32*GIB):
        self.constructor,self.allowed,self.monitor=constructor,allowed,monitor
        self.max_groups,self.rss_limit=max_groups,rss_limit
        self.groups=OrderedDict();self.hits=self.loads=self.evictions=self.peak_rss=0

    def observe(self):
        status=self.monitor();self.peak_rss=max(self.peak_rss,status['VmRSS'])
        if status['MemAvailable']<.2*status['MemTotal']:
            raise MemoryError('Historical replay host headroom fell below 20 percent')
        return status

    def __call__(self,folder,device='cpu',identity=None):
        folder=Path(folder).absolute();name=str(folder);key=(name,device)
        if name not in self.allowed or sha(folder/'complete.json')!=self.allowed[name]:
            raise ValueError('Cached historical replay group is unregistered or changed')
        if identity is not None and read(folder/'complete.json')['identity']!=identity:
            raise ValueError('Cached historical replay identity changed')
        self.observe()
        if key in self.groups:
            self.hits+=1;self.groups.move_to_end(key);group=self.groups[key]
        else:
            if len(self.groups)>=self.max_groups:
                self.groups.popitem(last=False);self.evictions+=1;gc.collect()
            group=self.constructor(folder,device,identity);self.loads+=1
            self.groups[key]=group
        while self.observe()['VmRSS']>self.rss_limit and len(self.groups)>1:
            self.groups.popitem(last=False);self.evictions+=1;gc.collect()
        if self.observe()['VmRSS']>self.rss_limit:
            raise MemoryError('One replay group exceeds the 32 GiB retained-memory limit')
        if str(device).startswith('cuda'):
            import torch
            free,total=torch.cuda.mem_get_info(device)
            if free<.2*total:raise MemoryError('Historical replay GPU headroom fell below 20 percent')
        return group

    def clear(self):
        self.groups.clear();gc.collect()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','scope','tools','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run,scope,tools,output=(getattr(args,n).resolve() for n in ('run','scope','tools','output'))
    tested=read(tools/'complete.json');probe=read(tools.parent/'reference_cache_probe_01/complete.json')
    manifest=tools/'source_manifest.json'
    if (not tested['passed'] or tested['source_manifest_sha256']!=sha(manifest)
            or not probe['passed'] or probe['source_manifest_sha256']!=sha(manifest)):
        raise ValueError('Model reuse tests and real prediction equality probe are required')
    for name,expected in read(manifest).items():
        if sha(tools/'source'/name)!=expected:raise ValueError('Tested model reuse source changed')
    admission=read(run/'scheduling/admission.json')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(admission['gpu_index']),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize,load_file
    runner,strict,context=initialize(run);runner.verify_environment(run/'environment.json')
    if context['prediction_storage']!='memory':raise ValueError('This adapter is registered for memory prediction only')
    for name,expected in read(scope/'source_manifest.json').items():
        if sha(scope/'source'/name)!=expected:raise ValueError('Final scientific dispatch source changed')
    load_file('development.predict.common.plan6_core_selection',scope/'source/plan6_core_selection.py')
    core=load_file('development.predict.common.plan6_core_final',scope/'source/plan6_core_final.py')
    from development.predict.common import plan6_final,plan6_model_io,plan6_legacy
    plan6_final.final_entries=core.final_entries
    tasks=[entry['task'] for entry in core.final_entries(run)]
    if len(tasks)!=14 or not all(runner.validate_completed(run,context,t) for t in tasks):
        raise ValueError('All fourteen final models must be strictly complete before replay')
    status=memory_status()
    if status['MemAvailable']-64*GIB<.2*status['MemTotal']:
        raise MemoryError('Model reuse needs 64 GiB admission above the host headroom floor')
    allowed={str(run/'models'/t['task_id']/'final_fit'):sha(run/'models'/t['task_id']/'final_fit/complete.json') for t in tasks}
    output.mkdir(parents=True,exist_ok=False)
    new_json(output/'identity.json',{'source_manifest_sha256':sha(manifest),'probe_sha256':sha(tools.parent/'reference_cache_probe_01/complete.json'),
        'model_manifests':allowed,'scientific_code_hash':context['code_hash'],'cache_groups':7,
        'retained_rss_limit_bytes':32*GIB,'phase_ram_admission_bytes':64*GIB,'frozen_daily_output_hash_checks_unchanged':True})
    original=plan6_model_io.FrozenGroup;cache=CachedGroups(original,allowed);started=time.monotonic()
    try:
        plan6_model_io.FrozenGroup=cache
        result=plan6_legacy.analyze_references(run)
        cache.clear();plan6_model_io.FrozenGroup=original
        if not all(runner.validate_completed(run,context,t) for t in tasks):raise ValueError('Final source model changed during replay')
        if result['historical_models']!=8 or result['comparisons']!=112:raise ValueError('Historical comparison coverage changed')
        status=memory_status()
        if status['VmHWM']>64*GIB:raise MemoryError('Historical replay exceeded its 64 GiB phase admission')
        new_json(output/'complete.json',{'passed':True,'source_manifest_sha256':sha(manifest),'identity_sha256':sha(output/'identity.json'),
            'legacy_comparison_sha256':sha(run/'metrics/legacy_comparison/complete.json'),'comparisons':112,'new_training':0,
            'group_constructor_calls':cache.loads,'group_cache_hits':cache.hits,'evictions':cache.evictions,
            'observed_peak_rss_bytes':status['VmHWM'],'elapsed_seconds':time.monotonic()-started,
            'original_prediction_hashes_verified_by_frozen_replay':True,'all_final_models_strictly_reverified':True})
    except Exception as error:
        new_json(output/f'failure_{time.time_ns()}.json',{'error':repr(error),'group_constructor_calls':cache.loads,'group_cache_hits':cache.hits});raise
    finally:
        plan6_model_io.FrozenGroup=original;cache.clear()


if __name__=='__main__':main()
