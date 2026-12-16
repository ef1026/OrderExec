"""Per-product Plan9 prediction workers. All market and calendar state is process-local."""
import sys
import time
import os
import json
from pathlib import Path
from .market import configure,calendar,FOLDS,sha

BASE=Path('development/predict/runs')


def run_path(product,run):
    if not run.replace('_','').isalnum() or not run.startswith('plan11_'):
        raise ValueError(run)
    return BASE/f'predict_{run}_{product}'


def identity(product,run):
    from ...common.partitions import write
    from ...common.plan8_registry import read
    from development.predict.run_plan9 import tasks
    root=run_path(product,run)
    files=[Path('plan11.md'),Path('evaluate.py'),Path('algos.py'),Path('data/prepare_shfe.py'),
           Path('development/predict/run_plan9.py'),Path(__file__).relative_to(Path.cwd()),
           Path(__file__).with_name('market.py').relative_to(Path.cwd())]
    for name in ('predict/common','predict/method','execution/common','execution/experiments/plan9'):
        files.extend((Path('development')/name).rglob('*.py'))
    jobs=[t for f in FOLDS for t in tasks('IM',f)]
    assert len(jobs)==152
    m=dict(calendar(product,True),run_id=root.name,smoke=run.endswith('_smoke'),tasks=jobs,
           sources={str(p):sha(p) for p in files},python=sys.executable)
    path=root/'manifest.json'
    if not path.exists():
        write(path,m)
    if read(path)!=m:
        raise ValueError('prediction run inputs changed')
    return root,m


def check_market(product,m):
    import numpy as np
    import evaluate as E
    from development.execution.common.forecasts import parents
    from development.predict.common.plan9_data import day_inputs
    from development.predict.common.labels import forward_labels
    for d in (m['folds']['IM']['F1']['output'][0],'2020-08-12','2022-08-02' if product=='AU' else '2020-07-22'):
        public,cases=parents('IM',d)
        expected=d==m['folds']['IM']['F1']['output'][0]
        assert bool(cases)==expected and len(cases)+2*len(public['skipped'])==72
        for ctx,x,obs,ready in day_inputs(Path('.'),'IM',d):
            assert x.shape==(len(ctx.ts),84) and np.isfinite(x[ready]).all()
            assert all(str(c).startswith(product) for c in set(ctx.s.contract))
            lab=forward_labels(ctx.s)
            assert np.all(lab['matched_time_ns'][lab['valid_mask']]<=ctx.ts[-1])
            for gap in np.flatnonzero(np.diff(ctx.ts)>2*10**9):
                assert not ready[gap+1]
                assert np.all(lab['matched_time_ns'][gap]<=ctx.ts[gap])
        for _,o,w,_ in cases:
            assert o.quantity==5 and o.tick==m['instrument'][0] and w[-1].ts<=o.deadline
            assert max(len(t.asks) for t in w)<=1 and max(len(t.bids) for t in w)<=1
        print(product,d,len(cases),'parents',len(public['skipped']),'skipped slots',flush=True)


def main(product,run,action,fold=None,folder=None,source=None):
    configure(product)
    import torch
    from development.predict import run_plan9 as P
    from ..plan9 import signals,forecast
    from ...common.plan8_registry import read
    from ...common.partitions import write,verify
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=run_path(product,run)
    if action=='init':
        root,m=identity(product,run)
        check_market(product,m)
        return
    m=read(root/'manifest.json')
    assert product==m['product']
    period=m['folds']['IM'][fold]
    if action=='prepare':
        tr,va=period['train'],period['valid']
        if m['smoke']:
            tr,va=tr[-2:],va[:1]
        print(product,fold,P.prepare('IM',tr,va,Path(folder),smoke=m['smoke']))
    elif action=='fit':
        task,=[t for t in m['tasks'] if t['fold']==fold and t['source']==source]
        forecast.run_worker(root,task,Path(folder),'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu',
                            f'models/IM/{fold}/{source}')
    elif action=='freeze':
        signals.freeze(root,'IM',fold)
        verify(root,'selections/IM/'+fold)
        if m['smoke']:
            loaded=signals.load(root,'IM',fold)
            d=period['output'][0]
            data,a=P.predict_day(loaded,d)
            assert a['ready'] and P.predict_day(signals.load(root,'IM',fold),d)[1]==a
            from development.execution.common.forecasts import parents
            from ..plan9 import execution
            from ..plan9.registry import registry
            import evaluate as E
            from development.execution.experiment import behavior_hash
            public,cases=parents('IM',d)
            view=signals.decision_view(data,cases)
            for spec in registry('probe')['strategies']:
                if spec['symbol']!='IM' or spec['method_id'] not in ('E0','E1') or spec['source'] not in ('P0','none'):
                    continue
                algo=execution.algo_for(spec,signals.provider('IM',spec['source'],[view]),None)
                for _,o,w,after in cases:
                    out=[behavior_hash(*E.simulate(o,w,algo,E.Sim(fill=f))) for f in ('queue','cross')]
                    assert out[0]==out[1]
            if not (root/'smoke.json').exists():
                write(root/'smoke.json',dict(product=product,parents=len(cases),audit=a))
    else:
        raise ValueError(action)


if __name__=='__main__':
    main(*sys.argv[1:])
