"""Plan9 quarterly preparation. Only committed out-of-fold training signals enter RAM."""
from .pipeline import (CommodityQueue, FIT, GIB, W, register, FOLDS, run_path, PRODUCTS,
                       Path, os, sha, fcntl, read, write, verify, persistent, tempfile)
from ..plan9.overlap import verify_day
from development.predict.common.plan9_data import fingerprint
import sys
import subprocess
import time


def snapshot(pr,m,f):
    assert f in FOLDS[:-1] and sha(pr/'manifest.json')==m['prediction']
    rel='selections/IM/'+f
    record=verify(pr,rel)
    sel=read(pr/rel/'selection.json')
    dates=m['folds']['IM'][f]
    assert not sel['smoke'] and dates['train']==sel['train_days'] and dates['valid']==sel['valid_days']
    assert len(record['inputs']['upstream'])==19
    return dict(forecast=fingerprint({k:v for k,v in sel.items() if k!='freeze_time'}),
                receipt=sha(pr/rel/'complete.json'),output=dates['output'],tolerance_ns=sel['tolerance_ns'])


def cache_path(root,f):
    return root/'audit/early'/(f+'.json')


def checked(root,pr,f,info):
    source=Path(info['ram'])
    assert source.resolve()==source and source.parent==Path('/dev/shm')
    assert source.name.startswith(root.name+'_early_'+f+'_')
    if not source.exists():return False
    assert source.stat().st_uid==os.getuid() and not source.stat().st_mode & 0o077
    s=snapshot(pr,read(root/'manifest.json'),f)
    assert info['selection']==s and sorted(info['days'])==s['output']
    mh=sha(root/'manifest.json')
    for day,item in info['days'].items():
        rel='parents/IM/'+day
        rec=verify_day(root,rel,s['forecast'],day,'IM',f,mh)
        assert item['receipt']==sha(root/rel/'complete.json')
        assert set(item['files'])==({'cases','ordinary','e0'} if rec['result']['parents'] else set())
        for k,h in item['files'].items():
            path=source/'IM'/day/k
            assert path.resolve()==path and sha(path)==h
    return True


def reuse(root,pr,ram,jobs):
    used=set()
    for f in FOLDS[:-1]:
        path=cache_path(root,f)
        if not path.exists():continue
        info=read(path)
        if not checked(root,pr,f,info):continue
        for day,item in info['days'].items():
            for key in item['files']:
                dst=ram/'IM'/day/key
                dst.parent.mkdir(parents=True,exist_ok=True)
                os.link(Path(info['ram'])/'IM'/day/key,dst)
            used.add(day)
    print('verified and attached',len(used),'training dates',flush=True)
    return [job for job in jobs if job[5] not in used]


def cleanup(root,pr):
    for f in FOLDS[:-1]:
        path=cache_path(root,f)
        if not path.exists():continue
        info=read(path)
        if checked(root,pr,f,info):
            src=Path(info['ram'])
            for day,item in info['days'].items():
                for key in item['files']:(src/'IM'/day/key).unlink()
                if item['files']:(src/'IM'/day).rmdir()
            (src/'IM').rmdir()
            src.rmdir()
            persistent(path.with_suffix('.released.json'),dict(cache=sha(path)))


def build(product,name,fold):
    root=register(product,name)
    pr=run_path(product,name)
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (root/'freeze.json').exists()
        m=read(root/'manifest.json')
        s=snapshot(pr,m,fold)
        target=cache_path(root,fold)
        assert not target.exists()
        ram=Path(tempfile.mkdtemp(prefix=root.name+'_early_'+fold+'_',dir='/dev/shm'))
        print('preparing',product,fold,ram,flush=True)
        q=CommodityQueue(root,ram,max_workers=16)
        jobs=[(root,pr,ram,FIT,'IM',d,fold) for d in s['output']]
        q.submit('OOF',W.populate,jobs,4,16,36*GIB)
        records={}
        for day in s['output']:
            rel='parents/IM/'+day
            rec=verify_day(root,rel,s['forecast'],day,'IM',fold,sha(root/'manifest.json'))
            names=('cases','ordinary','e0') if rec['result']['parents'] else ()
            records[day]=dict(receipt=sha(root/rel/'complete.json'),files={k:sha(ram/'IM'/day/k) for k in names})
        info=dict(selection=s,ram=str(ram),days=records)
        assert checked(root,pr,fold,info)
        for method in ('maker_taker','discrete_dp'):
            jobs=[(root,ram,'IM',d,method) for d,item in records.items() if item['files']]
            q.submit('collect',W.collect,jobs,2,16,36*GIB)
        persistent(root/'references/accepted/IM'/(fold+'.json'),s)
        write(target,info)
        print('accepted',product,fold,len(records),flush=True)


if __name__=='__main__':
    if len(sys.argv)==4:
        build(*sys.argv[1:])
    else:
        name=sys.argv[1]
        pending=[(x,f) for f in reversed(FOLDS[:-1]) for x in PRODUCTS]
        while pending:
            if all((run_path(x,name)/'freeze.json').exists() for x in PRODUCTS):break
            for x,f in pending[:]:
                root=Path('development/execution/runs')/f'execution_{name}_summary_{x}'
                if cache_path(root,f).exists():
                    pending.remove((x,f))
                    continue
                if not (run_path(x,name)/'selections/IM'/f/'complete.json').exists():continue
                subprocess.run([sys.executable,'-Bu','-m',__spec__.name,x,name,f],check=True)
                pending.remove((x,f))
                break
            else:
                if pending:time.sleep(45)
        print('quarterly preparation finished',flush=True)
