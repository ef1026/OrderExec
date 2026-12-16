"""Measure committed full-size forest reuse on two development dates."""
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent
RUN=ROOT/'development/predict/runs/predict_plan6_20261212_02'
SCOPE=RUN/'scopes/core162_01'
TOOLS=SCOPE/'reference_cache_tools_01'
OUTPUT=SCOPE/'reference_cache_large_forest_probe_01'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(TOOLS/'source'),str(RUN/'retention/source')]
from plan6_retention import new_json,read,sha,task_is_active
from run_with_retention import initialize
from run_plan6_reference_cache import CachedGroups,memory_status


def main():
    runner,strict,context=initialize(RUN)
    status=memory_status()
    if status['MemAvailable']-32*2**30<.2*status['MemTotal']:raise MemoryError('Insufficient probe headroom')
    for name,expected in read(TOOLS/'source_manifest.json').items():
        if sha(TOOLS/'source'/name)!=expected:raise ValueError('Tested cache source changed')
    task=next(t for t in read(SCOPE/'registry.json') if t['family']=='random_forest' and t['symbol']=='ETF' and t['fold']==2)
    if not task_is_active(RUN,task['task_id']):raise ValueError('The protected source training task is no longer active')
    folder=RUN/'models'/task['task_id']/'inner_fit';meta=strict(folder)
    dates=sorted(r['day'] for r in map(json.loads,(RUN/'data_days.jsonl').read_text().splitlines())
                 if r['symbol']=='ETF' and '2023-01-01'<=r['day']<='2023-03-31')[:2]
    assert len(dates)==2 and len(read(folder/meta['attempt']/'members.json')['members'])==6
    from development.predict.common.plan6_model_io import FrozenGroup
    from development.predict.common.plan6_predict import materialize_outputs,output_hashes
    expected_manifest=sha(folder/'complete.json');cache=CachedGroups(FrozenGroup,{str(folder):expected_manifest})
    expected={};timings=[];largest=0
    OUTPUT.mkdir(parents=True,exist_ok=False)
    try:
        for route in ('fresh','cached'):
            started=time.monotonic()
            for day in dates*2:
                group=FrozenGroup(folder) if route=='fresh' else cache(folder)
                _,outputs,_=materialize_outputs({**context,'device':'cpu','smoke':False},task,day,group)
                hashes=output_hashes(outputs)
                if day in expected:assert hashes==expected[day],(route,day)
                else:expected[day]=hashes
                largest=max(largest,sum(value.nbytes for value in outputs.values()))
                del outputs,group;gc.collect()
            timings.append({'route':route,'calls':4,'elapsed_seconds':time.monotonic()-started,
                'rss_bytes':memory_status()['VmRSS']})
        cache.clear()
        group=FrozenGroup(folder);del group;gc.collect()
        assert sha(folder/'complete.json')==expected_manifest and cache.loads==1 and cache.hits==3
        new_json(OUTPUT/'complete.json',{'passed':True,'task':task,'stage':'inner_fit','model_members':6,
            'dates':dates,'full_available_rows':True,'prediction_calls':8,'all_output_hashes_exact':True,
            'expected_output_hashes':expected,'maximum_daily_raw_output_bytes':largest,
            'peak_rss_bytes':memory_status()['VmHWM'],'timings':timings,
            'timing_caveat':'Sequential fresh then cached passes; filesystem and feature caches may be warmer. Not a controlled speedup estimate.',
            'cached_constructor_calls':cache.loads,'cache_hits':cache.hits,'new_training':0,
            'historical_review_dates_read':False,'formal_coverage_credit':0,'source_models_unchanged':True,
            'source_group_manifest_sha256':expected_manifest,'source_manifest_sha256':sha(TOOLS/'source_manifest.json'),
            'scientific_code_hash':context['code_hash'],'probe_source_sha256':sha(__file__)})
        print({k:v for k,v in read(OUTPUT/'complete.json').items() if k not in ('task','expected_output_hashes')},flush=True)
    except Exception as error:
        new_json(OUTPUT/f'failure_{time.time_ns()}.json',{'error':repr(error),'formal_models_not_changed':True});raise
    finally:cache.clear()


if __name__=='__main__':main()
