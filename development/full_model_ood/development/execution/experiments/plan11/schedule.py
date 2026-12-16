"""Plan11 forecast queue. Start with setsid, usage: schedule RUN SMOKE [private tmpfs]."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS',
            'NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[var]='1'
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1')

from collections import Counter
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from .market import PRODUCTS, FOLDS, GIB, sha
from .predict import run_path, BASE
from ..plan9.parallel_training import cards, NEURAL
from ..plan9.dispatch import capacity
from ..plan9.forecast import read, write, verify

MODULE='development.execution.experiments.plan11.predict'

# The final Plan9 five-card admission rule.
def available_card(status,running,now):
    current=Counter(a['card'] for a in running if a['card'] is not None)
    used=set(current)|{i for i,g in status.items() if g['project']}
    if len(used)>5:
        return None
    for i in current:
        g=status[i]
        if g['busy']:
            continue
        missing=max(0,current[i]-g['own'])
        if g['free']<(missing+1)*8192+.2*g['total']:
            continue
        newest=max(a['start'] for a in running if a['card']==i)
        if now-newest<12:
            return None
        if current[i]<6 and (current[i]<2 or g['util']<85):
            return i
    if len(used)>=5:
        return None
    idle=[i for i,g in status.items() if i not in used and not g['busy'] and g['util']<=5
          and g['total']-g['free']<=1024 and g['free']>=.2*g['total']+8192]
    return min(idle,key=lambda i:(-status[i]['free'],i),default=None)


def admit(root,m,fold,folder):
    pop=read(folder/'prepared.json')
    rows=read(Path('data/shfe.json'))['products'][m['product']]
    assert not pop['smoke'] and pop['fold']==fold and pop['symbol']=='IM'
    for part in ('train','valid'):
        days=pop[part]['days']
        assert [r['day'] for r in days]==m['folds']['IM'][fold][part]
        assert all(rows[r['day']].get('sha256')==r.get('sha256') for r in days)
    ref=root/f'populations/IM/{fold}.json'
    if not ref.exists():
        write(ref,pop)
    assert read(ref)==pop
    return pop


def anon(pid):
    try:
        lines=Path(f'/proc/{pid}/status').read_text().splitlines()
        return sum(int(l.split()[1]) for l in lines if l.startswith('RssAnon:'))/2**20
    except (FileNotFoundError,ProcessLookupError):
        return 0.


def run(name,smoke,tmp,log,transfer=None):
    roots={x:run_path(x,name) for x in PRODUCTS}
    manifests={}
    for x,root in roots.items():
        probe=run_path(x,smoke)
        check=read(probe/'smoke.json')
        assert check['product']==x and check['parents']==72 and check['audit']['ready']>0
        if x=='AU':
            assert len(read(probe/'serial.json'))==7
        subprocess.run([sys.executable,'-Bu','-m',MODULE,x,name,'init'],check=True)
        m=manifests[x]=read(root/'manifest.json')
        old=read(probe/'manifest.json')
        assert old['smoke'] and not m['smoke'] and old['data']==m['data']
        # The equality check for smoke IOC Working objects changed to behavior_hash.
        assert all(old['sources'][f]==h for f,h in m['sources'].items() if not f.endswith('/plan11/predict.py'))
        assert len(verify(probe,'selections/IM/F1')['inputs']['upstream'])==19
        (root/'logs').mkdir(exist_ok=True)
    def event(**d):
        line=json.dumps(dict(time=time.time(),**d))
        print(line,file=log,flush=True)
    cap=32
    active={}
    if transfer:
        from .handoff import take
        pid,prior,lock=transfer
        active,cap=take(pid,name,smoke,tmp,prior,lock)
    else:
        from .handoff import recover
        active,cap=recover(name,tmp,Path(log.name).parent)
    event(run=name,pid=os.getpid(),tmp=str(tmp),scheduler=sha(__file__),smoke=smoke)
    groups=[(x,f) for f in FOLDS for x in PRODUCTS]
    ready={}
    pending={}
    completed=0
    frozen=set()
    for x,f in groups:
        root=roots[x]
        key=x,f
        for job in manifests[x]['tasks']:
            if job['fold']!=f: continue
            source=job['source']
            rel=f'models/IM/{f}/{source}'
            if (root/rel/'complete.json').exists():
                a=verify(root,rel)
                assert a['inputs']['manifest']==sha(root/'manifest.json') and a['result']['task']==job
                completed+=1
            else:
                pending[x,f,source]=job
        if (root/f'selections/IM/{f}/complete.json').exists():
            verify(root,f'selections/IM/{f}')
            assert not any(k[:2]==key for k in pending)
            frozen.add(key)
        elif (tmp/x/f/'prepared.json').exists():
            ready[key]=admit(root,manifests[x],f,tmp/x/f)
    def start(k,action,reserve,card=None):
        x,f,s=k
        path=roots[x]/'logs'/f'{action}_{f}_{s}_{time.time_ns()}.log'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if card is None else status[card]['uuid'])
        cmd=[sys.executable,'-Bu','-m',MODULE,x,name,action,f,str(tmp/x/f),s]
        with path.open('x') as stream:
            p=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env)
        active[k]=dict(proc=p,action=action,start=time.monotonic(),card=card,reserve=reserve,path=path)
        event(job=k,action=action,pid=p.pid,card=card,log=str(path))
    def estimate(k):
        job=pending[k]
        n=sum(ready[k[:2]][part]['rows'] for part in ('train','valid'))
        seq=job['family'] in ('transformer','lstm','gru')
        return (1.65+n*3400/GIB) if seq else (2.1+n*1300/GIB)
    for k,r in list(active.items()):
        if k not in pending:
            active.pop(k)
            continue
        r['reserve']=estimate(k)
        event(job=k,action='adopt',pid=r['proc'].pid,card=r['card'],log=str(r['path']))
    began=time.monotonic()-(90 if active else 0)
    last=0
    adjust=time.monotonic()
    sample=completed
    rate=0
    failed=[]
    while len(frozen)<len(groups):
        now=time.monotonic()
        for k,r in list(active.items()):
            rc=r['proc'].poll()
            if rc is None: continue
            x,f,s=k
            root=roots[x]
            active.pop(k)
            if rc:
                print('FAILED',k,r['path'],r['path'].read_text()[-1600:],flush=True)
                failed.append(k)
                continue
            if r['action']=='prepare':
                ready[x,f]=admit(root,manifests[x],f,tmp/x/f)
            elif r['action']=='fit':
                receipt=verify(root,f'models/IM/{f}/{s}')
                assert receipt['inputs']['population']==sha(tmp/x/f/'prepared.json')
                assert receipt['result']['task']==pending.pop(k)
                completed+=1
                print('verified',completed,k,flush=True)
            else:
                verify(root,f'selections/IM/{f}')
                frozen.add((x,f))
                ready.pop((x,f))
                shutil.rmtree(tmp/x/f)
                event(released=str(tmp/x/f),selection=sha(root/f'selections/IM/{f}/complete.json'))
        if failed:
            if not active: raise RuntimeError(failed)
            time.sleep(5)
            continue
        snap=capacity(BASE,tmp)
        fast=snap['io_stall']<5 and snap['load']<170
        used=snap['project_bytes']/GIB
        slack=(snap['available']-.2*snap['total'])/GIB
        ceiling=384 if fast and now-began>45 and slack>120 else 256
        room=min(ceiling-used,slack)-16
        for r in active.values():
            rss=anon(r['proc'].pid)
            r['peak']=max(rss,r.get('peak',0))
            room-=max(0,max(r['reserve'],r['peak'])-rss)
        if now-adjust>90 and completed-sample>=4 and fast:
            speed=(completed-sample)/(now-adjust)
            tiers=[32,48,64,72]
            index=tiers.index(cap)
            if rate and speed<rate*1.1:
                cap=tiers[max(0,index-1)]
                rate=0
            else:
                rate=speed
                cap=tiers[min(index+1,3)]
            sample=completed
            adjust=now
        try:
            status=cards()
        except (OSError,ValueError,subprocess.SubprocessError):
            status={}
        cpu=sum(r['card'] is None for r in active.values())
        if now-last>=24:
            event(active=len(active),cpu=cpu,cap=cap,verified=completed,ready=list(ready),
                  used=used,room=room,ceiling=ceiling,host=snap,gpu=status)
            last=now
        if snap['free']<28*GIB or snap['io_stall']>15 or snap['load']>210:
            time.sleep(6)
            continue
        for x,f in groups:
            if len(active)>=84 or cpu>=cap: break
            if (x,f) in frozen: continue
            if (x,f) in ready:
                if not any(k[:2]==(x,f) for k in pending) and (x,f,'freeze') not in active and room>2:
                    start((x,f,'freeze'),'freeze',2)
                    cpu+=1
                    room-=2
                continue
            preparing=sum(r['action']=='prepare' for r in active.values())
            waiting=sum(1 for key in ready if any(k[:2]==key and k not in active
                        and j['family']!='transformer' for k,j in pending.items()))
            if preparing>=2 or waiting+preparing>=2 or room<25 or snap['shared_free']<60*GIB: continue
            if (x,f,'prepare') not in active:
                start((x,f,'prepare'),'prepare',25)
                room-=25
                cpu+=1
        # Give available GPU slots to the slowest outstanding sequence jobs first.
        gpu_work=any(v['card'] is not None for v in active.values())
        for k,job in sorted(pending.items(),key=lambda kv:kv[1]['family']!='transformer'):
            if len(active)>=84: break
            if k in active or k[:2] not in ready: continue
            fam=job['family']
            reserve=estimate(k)
            if room<reserve: continue
            card=available_card(status,list(active.values()),now) if status and fam in NEURAL else None
            if card is None and cpu>=cap: continue
            if fam=='transformer' and card is None and gpu_work: continue
            if card is not None: gpu_work=True
            start(k,'fit',reserve,card)
            cpu+=card is None
            room-=reserve
        time.sleep(5)
    assert completed==304 and not active and not pending
    from ..plan9.artifacts import persistent
    for x,root in roots.items():
        fingerprints={}
        for f in FOLDS:
            rel=f'selections/IM/{f}'
            verify(root,rel)
            fingerprints[f]=sha(root/rel/'complete.json')
        persistent(root/'freeze.json',dict(product=x,selections=fingerprints,manifest=sha(root/'manifest.json')))
    event(frozen=sorted(frozen),verified=completed)
    print('forecast matrix verified',completed,flush=True)


if __name__=='__main__':
    name,smoke,*paths=sys.argv[1:]
    base=run_path('AU',name)/'scheduling'
    base.mkdir(parents=True,exist_ok=True)
    with (BASE/'plan11.lock').open('a') as lock,(base/f'{time.time_ns()}.jsonl').open('x') as log:
        transfer=None
        if len(paths)==3:
            transfer=(int(paths[1]),base/paths[2],lock)
        else:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tmp=Path(paths[0]) if paths else Path(tempfile.mkdtemp(prefix=name+'.',dir='/dev/shm'))
        assert tmp.resolve()==tmp and tmp.parent==Path('/dev/shm') and tmp.name.startswith('plan11_')
        assert tmp.stat().st_uid==os.getuid() and not tmp.stat().st_mode&0o077
        run(name,smoke,tmp,log,transfer)
