"""Independent second-round provenance; never mutates first-round artifacts."""
from pathlib import Path
import hashlib
import json
import os
import platform
import shutil
import sys
import numpy as np
from common.artifacts import read_json, sha, shared
from common.features import feature_columns, column_weights, DIMS
from common.market import HORIZONS
from common.training import registrations, unique_models, model_dir, Predictor
from method.oracle_executor.experiment import CONFIG

ROOT = Path(__file__).resolve().parents[4]
SOURCE = 'decoupled_20261205_03'
PERIODS = {'execution_validation': ('2025-07-01','2025-12-31'),
           'final_evaluation': ('2026-01-01','2026-11-30')}

def out(run):
    return ROOT/'development/predict/runs/model_executor'/run

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)

def sid(r, canonical=False):
    return f"{r['method']}_{r['group']}_l{r['canonical_decay'] if canonical else r['decay']:.1f}_s{r['seed']}"

def registry():
    rows = [{**r,'strategy_id':sid(r),'model_id':sid(r,True)} for r in registrations()]
    for s in HORIZONS:
        for name in ('twap','off','oracle_feature_ready'):
            rows.append({'symbol':s,'method':name,'strategy_id':name,'model_id':None,
                         'group':None,'decay':None,'canonical_decay':None,'seed':None,'is_alias':False})
    return rows

def code_hashes():
    paths = [ROOT/'algos.py',ROOT/'evaluate.py',ROOT/'requirements.txt',ROOT/'plan/plan2.md',
             ROOT/'development/predict/configs/model_execution.json',ROOT/'development/predict/run_execution.py']
    # Reporting is downstream only and excluded from execution freeze.
    for base in ('common','method/ridge','method/mlp','method/oracle_executor','method/model_executor'):
        paths += [p for p in (ROOT/'development/predict'/base).glob('*.py')
                  if p.name not in ('reporting.py','statistics.py')]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}

def check_hashes(items):
    for p, expected in items.items():
        if sha(ROOT/p) != expected:
            raise ValueError(f'fingerprint mismatch: {p}')

def identity(run):
    return read_json(out(run)/'code_manifest.json')['identity']

def guard(run, final=False):
    record = read_json(out(run)/'code_manifest.json')
    check_hashes(record['files'])
    if final:
        frozen = read_json(out(run)/'execution_frozen.json')
        if frozen['identity'] != record['identity']:
            raise ValueError('execution freeze mismatch')
        for name, expected in frozen['files'].items():
            if sha(out(run)/name) != expected:
                raise ValueError(f'freeze file changed: {name}')
    return record['identity']

def completed(folder, expected):
    marker = Path(folder)/'complete.json'
    if not marker.exists():
        return False
    rec = read_json(marker)
    if rec['identity'] != expected:
        raise ValueError(f'partition identity mismatch: {folder}')
    for name, value in rec['files'].items():
        p = Path(folder)/name
        if not p.exists() or sha(p) != value:
            raise ValueError(f'incomplete/corrupt committed partition: {p}')
    return True

def commit(folder, expected, extra=None):
    folder=Path(folder)
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='complete.json' and '.tmp' not in p.name}
    atomic_json(folder/'complete.json', {'identity':expected,'files':files,**(extra or {})})

def dates(run, split):
    return read_json(out(run)/'data_manifest.json')['dates'][split]

def preflight(run, source=SOURCE):
    folder=out(run)
    if folder.exists():
        raise FileExistsError(f'use a new run id: {folder}')
    if source != SOURCE:
        raise ValueError('plan2 freezes the source run')
    source_dir=shared(ROOT,source)
    frozen=read_json(source_dir/'models_frozen.json')
    assert len(frozen['models'])==96 and len(registrations())==160
    models=[]
    expected_paths={str(model_dir(ROOT,source,**{k:r[k] for k in ('symbol','method','group','decay','seed')}).relative_to(ROOT)):r
                    for r in unique_models()}
    assert set(expected_paths)=={x['path'] for x in frozen['models']}
    for rec in frozen['models']:
        p=ROOT/rec['path']; r=expected_paths[rec['path']]
        assert sha(p/'complete.json')==rec['complete_sha256']
        assert sha(p/'calibration_edges.json')==rec['calibration_edges_sha256']
        pred=Predictor(p); m=pred.metadata
        assert m['columns']==feature_columns(r['group'])
        assert m['input_dim']==DIMS[r['group']] and m['output_dim']==6
        assert m['horizons_seconds']==list(HORIZONS[r['symbol']])
        np.testing.assert_array_equal(pred.weights,column_weights(r['group'],r['decay']))
        models.append({**rec,'symbol':r['symbol'],'model_id':sid(r,True),'files_sha256':m['files_sha256']})
    data=read_json(source_dir/'data_manifest.json')
    for f in data['files']:
        assert sha(ROOT/f['path'])==f['sha256'],f['path']
    date_map={split:{s:sorted(f['day'] for f in data['files'] if f['symbol']==s and lo<=f['day']<=hi)
                     for s in HORIZONS} for split,(lo,hi) in PERIODS.items()}
    for split,count in [('execution_validation',126),('final_evaluation',219)]:
        assert all(len(ds)==count for ds in date_map[split].values())
    date_map['smoke']={s:sorted(f['day'] for f in data['files'] if f['symbol']==s and not f.get('known_incomplete') and f['day']<='2024-12-31')[:2] for s in HORIZONS}
    cfg=read_json(ROOT/'development/predict/configs/model_execution.json')
    assert cfg['executor']==CONFIG
    files=code_hashes()
    source_manifest={'run_id':source,'models':models,'frozen_manifest_sha256':sha(source_dir/'models_frozen.json'),
                     'alignment_policy':read_json(source_dir/'alignment_policy.json'),
                     'source_code_sha256':frozen['code_sha256'],'new_training_runs':0}
    ident=digest({'code':files,'source':source_manifest,'config':cfg,'registry':registry(),'data':data})
    atomic_json(folder/'source_manifest.json',source_manifest)
    atomic_json(folder/'registry.json',registry())
    atomic_json(folder/'data_manifest.json',{'files':data['files'],'dates':date_map})
    atomic_json(folder/'config_snapshot.json',cfg)
    atomic_json(folder/'code_manifest.json',{'files':files,'identity':ident})
    import importlib.metadata as im
    atomic_json(folder/'environment.json',{'python':sys.executable,'version':sys.version,'platform':platform.platform(),
        'cpu_count':os.cpu_count(),'disk_free_bytes':shutil.disk_usage(ROOT).free,'device':'cpu',
        'versions':{x:im.version(x) for x in ('numpy','scikit-learn','torch','pyarrow','polars')},'worker_threads':1})
    atomic_json(folder/'recovery_history.json',[])
    atomic_json(folder/'execution_checklist.json',{'P0':'passed','unique_models':96,'registered_models':160,'registered_combinations':664})
    return {'run_id':run,'identity':ident,'models':96,'dates':{k:{s:len(v) for s,v in x.items()} for k,x in date_map.items()}}
