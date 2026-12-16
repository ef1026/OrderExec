"""Freeze the IM method universe and the Plan10 blocks before seeing any scores."""
import sys
from pathlib import Path
from collections import Counter
from .market import configure,calendar,sha,WINDOWS
from .predict import run_path
from ..plan9.registry import registry, digest
from ..plan9.artifacts import persistent
from ..plan10.contract import cuts,candidates,specs,SIZES
from ...common.plan8_registry import read


def register(product,name):
    configure(product)
    pr=run_path(product,name)
    pred=read(pr/'manifest.json')
    cal=calendar(product)
    assert not pred['smoke'] and all(pred[k]==v for k,v in cal.items())
    root=Path('development/execution/runs')/f'execution_{name}_summary_{product}'
    inputs=dict(cal,prediction=sha(pr/'manifest.json'),run_id=root.name,
                sources={str(p):sha(p) for p in Path('development/execution').rglob('*.py')
                         if 'runs' not in p.parts and 'plan11' not in p.parts},
                registration=sha(__file__),batch_size=128,retention="summary")
    reg=registry(digest(inputs),128)
    reg['strategies']=[s for s in reg['strategies'] if s['symbol']=='IM']
    reg['fits']={k:v for k,v in reg['fits'].items() if v['symbol']=='IM'}
    assert len(reg['strategies'])==9680 and len(reg['fits'])==4914
    assert Counter(v['window'] for v in reg['fits'].values())==dict.fromkeys(WINDOWS,819)
    assert sum(v['method_id'].startswith('PPO-') for v in reg['fits'].values())==4536
    pool=candidates(reg,{s['strategy_id'] for s in reg['strategies']},'IM')
    assert len(specs(pool))==818
    parts={s:{str(n):cuts(cal['dates'][s]['IM'],n) for n in SIZES}
           for s in ('execution_validation','historical_test')}
    for path,value in [('manifest',inputs),('registry',reg),('references/pbo',dict(pool=pool,splits=parts))]:
        persistent(root/(path+'.json'),value)
    print(product,root,len(reg["strategies"]),len(reg["fits"]),len(pool["groups"]),flush=True)
    return root


if __name__=='__main__':
    register(*sys.argv[1:])
