"""Execution workers. Bulk reusable inputs are owned by the current process tree in tmpfs."""
from functools import lru_cache
import pickle
import resource
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import signals, execution, compact, storage
from .registry import sha, digest
from ...common.plan8_registry import read,module
from ...common.forecasts import parents
from ...common.partitions import write,verify,publish
from ...common import ppo9
from development.predict import run_plan9 as predict


def init(writers):
    global gate
    gate=writers
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def invoke(fn,args):
    start=time.monotonic()
    name,meta=fn(*args)
    return dict(task=name,elapsed_s=time.monotonic()-start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                output_bytes=sum(f['bytes'] for f in meta['files'].values())+
                meta.get('result',{}).get('compact',{}).get('bytes',0),
                receipt=meta['input_sha256'])


@lru_cache(maxsize=1)
def model(pr,sym,fold):
    return signals.load(pr,sym,fold)


def save_temp(folder,obj):
    # The coordinator passes a fresh 0700 tmpfs tree, never an external input file.
    folder.parent.mkdir(exist_ok=True,parents=True)
    with folder.open('xb') as f:
        pickle.dump(obj,f,protocol=5)


def temp(folder):
    with folder.open('rb') as f:
        return pickle.load(f)


def populate(root,pr,ram,split,sym,day,fold,prepared=False):
    pred=model(pr,sym,fold)
    if prepared:
        if split!='execution_fit':
            raise ValueError('market precomputation is training-only')
        public=read(prepared/'parents'/sym/day/'parents.json')
        cases=temp(ram/sym/day/'cases')
        if [c[0] for c in cases]!=[r['parent_id'] for r in public['parents']]:
            raise ValueError('wrong prepared parents')
    else:
        public,cases=parents(sym,day)
    if not cases:
        raise ValueError('no eligible parents')
    data,audit=predict.predict_day(pred,day)
    view=signals.decision_view(data,cases)
    del data['contract'],data['session']
    scores=predict.score_day(pred,day,data)
    del data
    if not prepared:
        save_temp(ram/sym/day/'cases',cases)
    save_temp(ram/sym/day/'ordinary',view)
    if split=='execution_fit' and not prepared:
        save_temp(ram/sym/day/'e0',ppo9.e0(cases))
    def produce(folder):
        write(folder/'parents.json',public)
        write(folder/'oof.json',audit)
        write(folder/'scores.json',scores)
        return dict(parents=len(cases),signals=digest(audit),scores=digest(scores),
                    day=day,symbol=sym,split=split,fold=fold)
    path=f'parents/{sym}/{day}'
    inputs=dict(forecast=pred.identity,day=day,symbol=sym,split=split,manifest=sha(root/'manifest.json'))
    with gate:
        meta=publish(root,path,inputs,produce)
    result=meta['result']
    if (result['signals']!=digest(audit) or result['scores']!=digest(scores)
            or public!=read(root/path/'parents.json')):
        raise ValueError('forecast or parent regeneration disagreement')
    return path,meta


def collect(root,ram,sym,day,name):
    cases=temp(ram/sym/day/'cases')
    path=f'fit/shared/{name}/{sym}/{day}'
    inp=dict(upstream={f'parents/{sym}/{day}':sha(root/f'parents/{sym}/{day}/complete.json')})
    # Generate a private training table in RAM, limit durable commits independently.
    import tempfile
    import shutil
    with tempfile.TemporaryDirectory(dir=ram) as staging:
        def produce(folder):
            for f in Path(staging).iterdir():
                shutil.copyfile(f,folder/f.name)
            return info
        if (root/path/'complete.json').is_file():
            return path,verify(root,path,inp)
        info=module(name,'fit').collect(cases,Path(staging))
        with gate:
            return path,publish(root,path,inp,produce)


def combine_shared(root,ram,name,sym,days):
    """Keep E4 successor references valid after concatenating the daily tables."""
    dst=ram/'collect'/sym/name/days[0]
    dst.mkdir(parents=True)
    filenames=('trajectories','transitions') if name=='discrete_dp' else ('counterfactuals','replays')
    receipts={}
    for key in filenames:
        writer=None
        offset=0
        try:
            for day in days:
                path=f'fit/shared/{name}/{sym}/{day}'
                if key==filenames[0]:
                    verify(root,path)
                    receipts[path]=sha(root/path/'complete.json')
                table=pq.read_table(root/path/f'{key}.parquet',use_threads=False)
                if key=='transitions':
                    nxt=table['next_index'].to_numpy()
                    if (nxt>=len(table)).any() or (nxt < -1).any():
                        raise ValueError('successor out of day')
                    table=table.set_column(table.schema.get_field_index('next_index'),'next_index',
                                           pa.array(np.where(nxt<0,nxt,nxt+offset)))
                if writer is None:
                    writer=pq.ParquetWriter(dst/f'{key}.parquet',table.schema,compression='zstd')
                writer.write_table(table)
                offset+=len(table)
        finally:
            if writer is not None:
                writer.close()
    return dst,digest(receipts)


@lru_cache(maxsize=1)
def training_cases(ram,sym,days):
    return [c for d in days for c in temp(ram/sym/d/'cases')]


@lru_cache(maxsize=1)
def tolerance(root,sym):
    if (root/'references/predict.json').exists():
        refs=read(root/'references/predict.json')['folds'][sym]
    else:
        refs={p.stem:read(p) for p in (root/'references/accepted'/sym).glob('F*.json')}
    return {day:v['tolerance_ns'] for v in refs.values() for day in v['output']}


def daily_view(root,ram,sym,day,oracle):
    view=temp(ram/sym/day/'ordinary')
    if oracle:
        return signals.oracle_view(sym,day,view['ts'],view['raw'],tolerance(root,sym)[day])
    return view


@lru_cache(maxsize=1)
def train_source(root,ram,sym,days,source):
    return signals.provider(sym,source,(daily_view(root,ram,sym,d,source=='oracle') for d in days))


def prepare_baseline(root,ram,sym,days,source):
    cases=training_cases(ram,sym,days)
    p=train_source(root,ram,sym,days,source)
    reference={}
    for d in days:
        reference.update(temp(ram/sym/d/'e0'))
    b=ppo9.prepare(cases,p,reference)
    path=ram/'baselines'/sym/days[0]/source
    save_temp(path,b)
    return str(path.relative_to(ram)),dict(input_sha256=digest(b['prep']),files={})


def recover(root,path,folder,contract):
    """Only accept complete epoch boundaries from a matching, already archived attempt."""
    key=digest(path)[:24]
    for attempt in reversed(sorted((root/'audit/failed'/key).glob('attempt_*'))):
        old=attempt/path
        claim=root/'logs'/key/attempt.name/'claim.json'
        if not (old/'checkpoint.sha256').is_file() or not claim.is_file():
            continue
        if read(claim)['input_sha256']!=digest(contract):
            continue
        if (not (old/'checkpoint.pt').is_file() or
                (old/'checkpoint.sha256').read_text()!=sha(old/'checkpoint.pt')):
            continue
        files=['checkpoint.pt','checkpoint.sha256']
        state=ppo9._restore(old)
        for entry in state['history']:
            if 'beta_file' in entry:
                f=entry['beta_file']
                if Path(f).name!=f or not (old/f).is_file() or sha(old/f)!=entry['beta_sha256']:
                    break
                files.append(f)
        else:
            import shutil
            for f in files:
                shutil.copyfile(old/f,folder/f)
            write(folder/'restored.json',dict(attempt=attempt.name,history=len(state['history']),
                                              checkpoint=sha(old/'checkpoint.pt')))
            return


def fit_one(root,ram,days,spec,contract,shared,smoke=False):
    path=spec['folder']
    if (root/path/'complete.json').is_file():
        return path,verify(root,path,contract)
    sym,source=spec['symbol'],spec['source']
    cases=training_cases(ram,sym,days)
    p=train_source(root,ram,sym,days,source)
    baseline=temp(ram/'baselines'/sym/days[0]/source) if spec['method_id'].startswith('PPO-') else None
    def produce(folder):
        if baseline is not None:
            with gate:
                recover(root,path,folder,contract)
        return execution.fit(spec,folder,cases,p,baseline,shared,smoke,writer=gate)
    return path,publish(root,path,contract,produce)


@lru_cache(maxsize=256)
def artifact(root,fit_id):
    spec=read_registry(root)[fit_id]
    path=spec['folder']
    if sha(root/path/'complete.json')!=frozen(root)[fit_id]:
        raise ValueError('unfrozen model')
    verify(root,path)
    return execution.load(root/path,spec)


@lru_cache(maxsize=1)
def read_registry(root):
    return read(root/'registry.json')['fits']


@lru_cache(maxsize=1)
def frozen(root):
    return read(root/'freeze.json')['fits']


@lru_cache(maxsize=1)
def replay_view(root,ram,sym,day,oracle):
    return temp(ram/sym/day/'cases'),daily_view(root,ram,sym,day,oracle)


def replay(root,ram,split,sym,day,batch,specs,probe=False):
    rel=f'daily/{split}/{sym}/{day}/{batch}'
    parent=f'parents/{sym}/{day}'
    inputs=dict(upstream={parent:sha(root/parent/'complete.json')},strategies=digest(specs),
                freeze=sha(root/'freeze.json'))
    if split=='historical_test':
        inputs['review']=sha(root/'review.lock.json')
    inputs['retention']='probe' if probe else 'summary'
    if (root/rel/'complete.json').exists():
        receipt=verify(root,rel,inputs)
        if sha(compact.scratch(root,rel))!=receipt['result']['compact']['sha256']:
            raise ValueError('corrupt recovery data')
        return rel,receipt
    public=read(root/parent/'parents.json')['parents']
    cases,view=replay_view(root,ram,sym,day,batch.startswith('oracle_'))
    import tempfile
    import shutil
    with tempfile.TemporaryDirectory(dir=ram) as staging:
        result=execution.replay(Path(staging),public,cases,view,specs,lambda s:artifact(root,s['fit_id']))
        table=storage.restore(Path(staging),result,public,root.name,split,
                              storage.PARENT_COLS+storage.DIAGNOSTIC_COLS)
        payload,info=compact.encode(table,public,specs,root.name,split)
        def produce(folder):
            compact.save(root,rel,payload,info)
            if probe:
                for f in Path(staging).iterdir():
                    shutil.copyfile(f,folder/f.name)
                return dict(result,compact=info)
            return dict(rows=result['rows'],timing=result['timing'],compact=info)
        with gate:
            return rel,publish(root,rel,inputs,produce)

