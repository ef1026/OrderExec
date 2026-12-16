"""Fit complete training suffixes while the other forecast workers finish."""
import sys
from . import pipeline as P
from .early import reuse, cache_path


def fit(product,name,limit,windows):
    root=P.register(product,name)
    pr=P.run_path(product,name)
    m=P.read(root/'manifest.json')
    reg=P.read(root/'registry.json')
    calendar=m['dates'][P.FIT]['IM']
    with (root/'scheduler.lock').open('a') as lock:
        P.fcntl.flock(lock,P.fcntl.LOCK_EX)
        assert not (root/'freeze.json').exists()
        P.persistent(root/'references/runner.json',
                     {p.name:P.sha(p) for p in P.Path(__file__).parent.glob('*.py')})
        with P.tempfile.TemporaryDirectory(dir='/dev/shm',prefix=root.name+'_fit_') as tmp:
            q=P.CommodityQueue(root,P.Path(tmp),max_workers=limit)
            reuse(root,pr,q.ram,[])
            keys={}
            for f in P.FOLDS[:-1]:
                path=cache_path(root,f)
                if not path.exists():
                    continue
                info=P.read(path)
                assert P.read(root/'references/accepted/IM'/(f+'.json'))==info['selection']
                for d,item in info['days'].items():
                    assert d not in keys and item['receipt']==P.sha(root/f'parents/IM/{d}/complete.json')
                    keys[d]=item['receipt']
            for w in windows:
                dates=tuple(calendar[-P.WINDOWS[w]:])
                assert keys.keys()>=set(dates)
                days=tuple(d for d in dates if P.verify(root,f'parents/IM/{d}')['result']['parents'])
                assert set(dates)-set(days)==({'2022-08-02'}&set(dates) if product=='AU' else set())
                assert all((q.ram/'IM'/d/'cases').is_file() for d in days)
                P.persistent(root/f'audit/windows/{w}.json',dict(calendar=list(dates),eligible=list(days),
                             receipts=P.digest({d:keys[d] for d in dates})))
                print('training',product,w,len(days),limit,flush=True)
                P.fit_window(q,reg,w,keys,dates,days,36*P.GIB)


if __name__=='__main__':
    fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4:])
