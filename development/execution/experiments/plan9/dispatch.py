"""Bounded process queues, independent write permits and admission from live resource readings."""
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import shutil
import time

from . import workers
from .registry import SYMBOLS
from ...common.plan8_registry import read

GIB=2**30
MIB=2**20


def capacity(root,ram):
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
         if s.startswith(('MemAvailable:','MemTotal:'))}
    tmp=shutil.disk_usage(ram)
    pressure=Path('/proc/pressure/io')
    stall=float(pressure.read_text().split()[1].split('=')[1]) if pressure.exists() else 0.
    old=0
    private=0
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if path.stat().st_uid!=os.getuid():
                continue
            args=path.read_bytes().replace(b'\0',b' ')
            status=path.with_name('status').read_text()
            private+=sum(int(l.split()[1])*1024 for l in status.splitlines() if l.startswith('RssAnon:'))
        except (PermissionError,ProcessLookupError,FileNotFoundError):
            continue
        if b'development.predict.run_plan6 worker --run' in args and b'python' in args.split(b' ')[0]:
            old+=1
    return dict(free=shutil.disk_usage(root).free,shared_free=tmp.free,project_bytes=private+tmp.used,
                available=mem['MemAvailable'],total=mem['MemTotal'],io_stall=stall,prior_workers=old,
                cpu_count=len(os.sched_getaffinity(0)),load=os.getloadavg()[0])


def projected(smoke,reg,review=None):
    """Estimate variable rows and fixed filesystem overhead separately."""
    trial=read(smoke/'complete.json')
    by_split={}
    overhead={}
    for sym in SYMBOLS:
        s=trial['results'][sym][str(reg['batch_size'])]
        # 92 parents per day, both fills. Include all diagnostics even without compression.
        raw=92*2*12+2*8*42
        bytes_per_day=max(raw,s['compact_bytes']/(s['strategies']*s['days']))
        strategies=[r for r in reg['strategies'] if r['symbol']==sym]
        selected=[r for r in strategies if r['strategy_id'] in review] if review is not None else None
        upper=(len(strategies)+sum(r['window'] is None for r in strategies))//2
        for split,days,count in [('execution_validation',60,len(strategies)),
                                ('historical_test',219,len(selected) if selected is not None else upper)]:
            batches={r['batch'] for r in (strategies if selected is None or split=='execution_validation' else selected)}
            by_split[sym+'/'+split]=int(days*count*bytes_per_day)
            overhead[sym+'/'+split]=days*len(batches)*48*1024
    # Each PPO epoch keeps the sample count and rolling hash. No raw Beta files.
    return dict(replay=by_split,overhead=overhead,fits=len(reg['fits'])*350*1024,shared=2*GIB,
                statistics=GIB,io_margin=1.25,minimum_free=10*GIB)


def allowed(snap,used_ram,worker_ram,ceiling,reserve):
    old=snap['prior_workers']
    if (snap['free'] < reserve+(10+old*4)*GIB or snap['shared_free']<4*GIB or
            snap['available']<.20*snap['total']+worker_ram):
        return 0
    if 'cpu_count' in snap:
        occupied=snap.get('project_bytes',0)
        fast=(snap['available']+occupied>=.20*snap['total']+384*GIB and snap['io_stall']<5 and
              snap['load']<.75*snap['cpu_count'])
        limit=((384 if fast else 256)-old*20)*GIB-used_ram
        ceiling=min(ceiling,max(1,int(.75*snap['cpu_count'])-old))
        if snap['load']>.9*snap['cpu_count']:
            ceiling=min(ceiling,8)
    else:
        limit=min(128,224-old*20)*GIB-used_ram
    return max(0,min(ceiling,int(limit//worker_ram)))


class Queue:
    """The coordinator is the only writer of aggregate logs, not of worker partitions."""
    def __init__(self,root,ram,max_workers=32,writers=1):
        self.root,self.ram=root,ram
        self.max_workers=max_workers
        self.writers=writers
        self.folder=root/'scheduling'
        self.folder.mkdir(exist_ok=True)
        self.start_free=shutil.disk_usage(ram).free
        self.received=0
        self.gate=mp.get_context('spawn').BoundedSemaphore(self.writers)

    def submit(self,phase,fn,jobs,worker_gib,ceiling,reserve):
        pending=iter(jobs)
        first=next(pending,None)
        if first is None:
            return
        max_workers=min(ceiling,self.max_workers)
        level=min(max_workers,8 if self.max_workers>16 else 4)
        slots={}
        ctx=mp.get_context('spawn')
        gate=self.gate
        rate=None
        prior=time.monotonic()
        completed=0
        rounds=0
        stalled=0
        with ProcessPoolExecutor(max_workers,mp_context=ctx,initializer=workers.init,initargs=(gate,)) as pool, \
             (self.folder/'usage.jsonl').open('a') as usage, (self.folder/'dispatch.jsonl').open('a') as log:
            while first is not None or slots:
                snap=capacity(self.root,self.ram)
                used=max(0,self.start_free-snap['shared_free'])
                remaining=max(GIB,reserve-self.received)
                n=allowed(snap,used,worker_gib*GIB,level,remaining)
                # Include other fold builders and fit pools. Do not count each shared mapping again.
                headroom=min(384*GIB-snap['project_bytes'],snap['available']-.2*snap['total'])
                n=min(n,len(slots)+max(0,int((headroom-12*GIB)//(worker_gib*GIB))))
                stalled=stalled+1 if snap['io_stall']>10 else 0
                if stalled>=2:
                    level=max(1,level//2)
                    n=min(n,level)
                    stalled=0
                before=len(slots)
                while first is not None and len(slots)<n:
                    fut=pool.submit(workers.invoke,fn,first)
                    slots[fut]=time.monotonic()
                    first=next(pending,None)
                if len(slots)>before or n==0:
                    log.write(json.dumps(dict(time=time.time(),phase=phase,running=len(slots),cap=level,
                                          reserved_bytes=remaining,limit=n,**snap))+'\n')
                    log.flush()
                if not slots:
                    if first is not None:
                        if snap['free']<remaining+(10+4*snap['prior_workers'])*GIB:
                            print('waiting for storage',phase,snap['free'],remaining,flush=True)
                            time.sleep(120)
                            continue
                        print('waiting for memory',phase,snap['available'],snap['shared_free'],flush=True)
                        time.sleep(30)
                        continue
                    break
                done,_=wait(slots,timeout=30,return_when=FIRST_COMPLETED)
                for fut in done:
                    slots.pop(fut)
                    try:
                        result=fut.result()
                    except BaseException:
                        for remaining in slots:
                            remaining.cancel()
                        raise
                    usage.write(json.dumps(dict(phase=phase,**result))+'\n')
                    usage.flush()
                    self.received+=result['output_bytes']
                    completed+=1
                if completed>=2*level:
                    now=time.monotonic()
                    throughput=completed/max(.001,now-prior)
                    log.write(json.dumps(dict(phase=phase,time=time.time(),completed=completed,
                                              per_minute=throughput*60,cap=level,**snap))+'\n')
                    log.flush()
                    if rate is None or (throughput>=rate*1.1 and snap['io_stall']<5):
                        level=min(max_workers,level*2 if level<16 else level+8)
                        rounds=0
                    elif throughput<rate*.9:
                        rounds+=1
                        if rounds>=2:
                            level=max(1,level//2)
                            rounds=0
                    completed,rate,prior=0,throughput,now

