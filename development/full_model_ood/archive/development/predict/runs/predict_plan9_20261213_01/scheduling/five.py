"""Run-local scheduling revision. Does not alter feature, label or model code."""
from development.execution.experiments.plan9.parallel_training import *
from development.execution.experiments.plan9.dispatch import capacity
import signal
from collections import defaultdict

root=F.BASE/'runs'/'predict_plan9_20261213_01'
folder=root/'scheduling'
legacy={3939000}
bases={f:Path('/dev/shm/predict_plan9_20261213_01_parallel_ljpz4k5z')/f for f in ('F3','F4','F5')}
bases['F7']=Path('/dev/shm/predict_plan9_20261213_01_priority_F7_u2m80y_x')
rank=('F7','F6','F5','F4','F3','EVAL','F2','F1')

for f in ('F6','EVAL'):
    bases[f]=Path('/dev/shm/predict_plan9_20261213_01_extra_pt2ffpxa')/f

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


def live():
    out={}
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if f.stat().st_uid!=os.getuid():continue
            args=f.read_bytes().split(b'\0')
            if args[3:5]!=[F.MODULE.encode(),root.name.encode()]:continue
            pid=int(f.parent.name)
            if os.getpgid(pid) not in legacy|{os.getpgrp()}:raise RuntimeError('unknown predictor')
            key=args[-2].decode()
            if key in out:raise RuntimeError('duplicate active predictor')
            lines=(f.parent/'status').read_text().splitlines()
            rss=sum(int(l.split()[1]) for l in lines if l.startswith('RssAnon:'))/2**20
            out[key]=(pid,rss)
        except (ProcessLookupError,FileNotFoundError):pass
    return out


def devices():
    def value(kind,cols):
        data=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+cols,'--format=csv,noheader,nounits'],text=True)
        return [v.split(', ') for v in data.splitlines() if v.strip()]
    pids,other,project={},set(),set()
    for uid,pid in value('compute-apps','gpu_uuid,pid'):
        try:
            pid=int(pid)
            if os.getpgid(pid) in legacy|{os.getpgrp()}:
                pids[pid]=uid
                project.add(uid)
            else:
                other.add(uid)
                a=(Path('/proc')/str(pid)/'cmdline').read_bytes()
                if b'development.predict.' in a or b'development.execution.' in a:project.add(uid)
        except (OSError,ValueError): other.add(uid)
    status={int(i):dict(uuid=u,free=int(free),total=int(total),util=int(util),busy=u in other,
        project=u in project,own=list(pids.values()).count(u))
        for i,u,free,total,util in value('gpu','index,uuid,memory.free,memory.total,utilization.gpu')}
    return status,{p:i for p,u in pids.items() for i,g in status.items() if g['uuid']==u}


def claim():
    old=live()
    assert old and all(os.getpgid(pid) in legacy for pid,_ in old.values())
    for pid in legacy:
        p=Path('/proc')/str(pid)
        args=(p/'cmdline').read_bytes()
        assert os.getpgid(pid)==pid and root.name.encode() in args
        assert args.endswith(b'/scheduling/unified.py\x00') and sha(folder/'unified.py')==F.read(folder/'handoff.json')['source']
    assert (root/'scheduler.lock').stat().st_ino==171847220
    print('handoff preflight passed',len(old),flush=True)
    stopped=[]
    try:
        for pid in legacy:
            os.kill(pid,signal.SIGSTOP)
            stopped.append(pid)
        time.sleep(.5)
        # No training process is signalled. Each detached worker publishes its own atomic receipt.
        old=live()
        assert all((Path('/proc')/str(pid)/'stat').read_text().split()[2]=='T' for pid in legacy)
        assert all(os.getpgid(pid) in legacy for pid,_ in old.values())
        info={p:pid for p,(pid,rss) in old.items()}
        F.write(folder/'handoff5.json',dict(prior=sha(folder/'handoff.json'),previous=sorted(legacy),adopting=info,controller=os.getpid(),
            source=sha(Path(__file__)),manifest=sha(root/'manifest.json'),gpu_limit=5,ram_gib=[256,384]))
        for pid in legacy:os.kill(pid,signal.SIGTERM)
    finally:
        for pid in stopped:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
    return info


def dispatch(root,t,shared,uid,slot,key,cores):
    # Reuse forecast.dispatch and the same number of allowed CPUs inside each worker.
    first=(slot*4)%(len(cores)-3)
    # Choose a contiguous window of 96 so taskset's four-CPU groups are disjoint up to 64 jobs.
    base=min(first,len(cores)-96)
    os.sched_setaffinity(0,cores[base:base+96])
    return F.dispatch(root,t,shared,uid,(first-base)//4,key)


def schedule(manifest,targets,ready,old,tmp):
    cores=sorted(os.sched_getaffinity(0))
    events=(folder/f'five_{time.time_ns()}.jsonl').open('x')
    active={}
    status,pids=devices()
    for k,pid in old.items():
        if k not in targets:continue
        uid=pids.get(pid)
        if targets[k]['family'] in NEURAL and uid is None:
            for v in (Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0'):
                if v.startswith(b'CUDA_VISIBLE_DEVICES='):
                    uid=next(i for i,g in status.items() if g['uuid']==v.split(b'=')[1].decode())
        active[k]=dict(card=uid,start=0,pid=pid)
    pending=set(targets)-active.keys()
    done=set()
    preparing={}
    jobs={}
    last=0
    start=time.monotonic()
    cap=32
    newly=0
    peak=defaultdict(float)
    def priority(k):
        t=targets[k]
        return (t['family'] not in NEURAL,t['mode']!='T3',rank.index(t['fold']),t['route']!='P1',t['source'])
    with ThreadPoolExecutor(84) as pool,ProcessPoolExecutor(2,mp_context=mp.get_context('spawn')) as prep:
        for fold in rank:
            if fold not in bases:bases[fold]=tmp/fold
            for sym in ('ETF','IM'):
                if (fold,sym) not in ready and any(t['fold']==fold and t['symbol']==sym for t in targets.values()):
                    preparing[prep.submit(build_population,root,manifest,fold,sym,bases[fold]/sym)]=(fold,sym)
        while active or pending:
            for fut in list(preparing):
                if fut.done():
                    fut.result()
                    ready.add(preparing.pop(fut))
            now=time.monotonic()
            processes=live()
            for k,rec in list(active.items()):
                if k in jobs:
                    if not jobs[k].done():continue
                    try:jobs.pop(k).result()
                    except Exception as ex:
                        print('failed',k,ex,flush=True)
                        raise
                elif k in processes:continue
                m=F.verify(root,k)
                if m['result']['task']!=targets[k] or m['inputs']['manifest']!=sha(root/'manifest.json'):
                    raise ValueError('unexpected fit')
                print('verified',k,flush=True)
                active.pop(k)
                done.add(k)
                newly+=1
                t=targets[k]
                if not any(targets[x]['symbol']==t['symbol'] and targets[x]['fold']==t['fold'] for x in set(active)|pending):
                    freeze(root,t['symbol'],t['fold'])
                    print('selection frozen',t['symbol'],t['fold'],flush=True)
            state=capacity(root,tmp)
            free=state['available']/F.GIB
            ceiling=384 if free>.2*state['total']/F.GIB+120 and state['load']<200 else 256
            measured=state['project_bytes']/F.GIB
            # Current anonymous RSS and shared pages are charged once. Add only unmaterialized growth.
            reserve=0.
            def estimate(t):
                if t['family'] in NEURAL:return 5.5
                return 5.5 if t['symbol']=='IM' else 3.
            for k,r in active.items():
                mem=processes.get(k,(0,0))[1]
                peak[k]=max(peak[k],mem)
                age=now-r['start']
                reserve+=max(0,estimate(targets[k])-mem) if age<70 else max(.25,peak[k]-mem)
            budget=min(ceiling-measured,free-.2*state['total']/F.GIB)-reserve-12-6*len(preparing)
            status,pids=devices()
            cpu=sum(v['card'] is None for v in active.values())
            if now-start>45 and (newly>=2 or now-start>90) and state['io_stall']<5 and state['load']<170:cap=48
            if now-start>150 and (newly>=5 or now-start>240) and state['io_stall']<5 and state['load']<170:cap=64
            if now-start>300 and newly>=10 and state['io_stall']<5 and state['load']<170:cap=72
            submitted=[]
            for key in sorted(pending,key=priority):
                t=targets[key]
                if (t['fold'],t['symbol']) not in ready or estimate(t)>budget:continue
                if state['free']/F.GIB<28 or state['io_stall']>15 or state['load']>210 or len(active)>=84:break
                card=None
                if t['family'] in NEURAL:
                    card=available_card(status,list(active.values()),now)
                    if card is None:continue
                elif cpu>=cap:continue
                if (root/key/'complete.json').is_file() or key in processes:raise ValueError('unexpected parallel writer')
                slot=min(set(range(84))-{r.get('slot') for r in active.values()})
                gpu=None if card is None else status[card]['uuid']
                jobs[key]=pool.submit(dispatch,root,t,bases[t['fold']]/t['symbol'],gpu,slot,key,cores)
                active[key]=dict(slot=slot,start=now,card=card)
                submitted.append((key,card))
                pending.remove(key)
                budget-=estimate(t)
                cpu+=card is None
            if submitted or now-last>=30:
                events.write(json.dumps(dict(time=time.time(),submitted=submitted,active=len(active),cpu=cpu,cap=cap,
                    completed=newly,available=free,measured=measured,peak_anon=max(peak.values(),default=0),
                    increment=reserve,room=budget,ram=ceiling,io=state['io_stall'],load=state['load'],gpu=status))+'\n')
                events.flush()
                last=now
            if active or pending:time.sleep(6)
    events.close()
    assert set(targets)==done


def main():
    manifest=F.check(root,False)
    assert F.read(root/'scheduling/parallel.json')['scheduler']==sha(Path(T.__file__).with_name('parallel_training.py'))
    assert not (root/'freeze.json').exists()
    ready=set()
    targets={}
    for f in FOLDS:
        for s in SYMBOLS:
            if f in bases:
                tmp=bases[f]/s
                assert tmp.resolve()==tmp and tmp.stat().st_uid==os.getuid()
                assert F.read(tmp/'prepared.json')==F.read(root/f'populations/{s}/{f}.json')
                ready.add((f,s))
            for t in tasks(s,f):
                k=f"models/{s}/{f}/{t['source']}"
                if not (root/k/'complete.json').is_file():targets[k]=t
                else:
                    m=F.verify(root,k)
                    assert m['result']['task']==t and m['inputs']['manifest']==sha(root/'manifest.json')
    assert shutil.disk_usage('/dev/shm').free>90*F.GIB
    print('prechecked',len(targets),'prepared',sorted(ready),flush=True)
    assert all((t['fold'],t['symbol']) in ready for t in targets.values())
    assert len(live())>0 and all(os.getpgid(pid)==3939000 for pid,_ in live().values())
    assert sha(folder/'unified.py')==F.read(folder/'handoff.json')['source']
    assert not (folder/'handoff5.json').exists()
    if '--check' in __import__('sys').argv:return
    registered=claim()
    with (root/'scheduler.lock').open('rb') as lock,(folder/'priority_F7.lock').open('rb') as fast:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fcntl.flock(fast,fcntl.LOCK_EX)
        for k in list(targets):
            if (root/k/'complete.json').is_file():
                F.verify(root,k)
                targets.pop(k)
        print('adopted',len(registered),'remaining',len(targets),flush=True)
        with tempfile.TemporaryDirectory(prefix=root.name+'_extra_',dir='/dev/shm') as td:
            schedule(manifest,targets,ready,registered,Path(td))
        refs={}
        for f in FOLDS:
            for s in SYMBOLS:
                freeze(root,s,f)
                refs[s+'/'+f]=sha(root/f'selections/{s}/{f}/complete.json')
        assert len(list((root/'models').rglob('complete.json')))==256
        F.write(root/'freeze.json',dict(manifest=sha(root/'manifest.json'),folds=refs,tasks=256,
            scheduling=sha(folder/'handoff5.json'),time=datetime.now(timezone.utc).isoformat()))
        print('all predictions verified',flush=True)
if __name__=='__main__':main()

