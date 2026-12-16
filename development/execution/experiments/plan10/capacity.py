"""Single-writer resource sampling and CPU performance test using disposable real orders."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from .contract import read
from .contract import V,require,sha
from ...common.partitions import write
from . import replay

GIB=2**30
LEVELS=(48,64,80,96)


def context():
    mp.set_forkserver_preload([replay.__name__])
    return mp.get_context('forkserver')


def resources(root):
    mem={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines())}
    io=Path('/proc/pressure/io')
    stall=float(io.read_text().split()[1].split('=')[1]) if io.exists() else 0.
    pss=0
    # PSS counts each shared page fractionally, including shared libraries.
    for path in Path('/proc').glob('[0-9]*/smaps_rollup'):
        try:
            if path.stat().st_uid==os.getuid():
                pss+=sum(int(line.split()[1])*1024 for line in path.read_text().splitlines() if line.startswith('Pss:'))
        except (PermissionError,ProcessLookupError,FileNotFoundError):
            continue
    cpu=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return dict(pss=pss,free=shutil.disk_usage(root).free,available=mem['MemAvailable'],total=mem['MemTotal'],
                io_pressure=stall,iowait=cpu[4],ticks=sum(cpu),cpus=len(os.sched_getaffinity(0)),
                load=os.getloadavg()[0])


def room(s,budget,extra=0):
    return (s['pss']+extra<budget*GIB and s['free']>12*GIB and
            s['available']-extra>.2*s['total'] and s['io_pressure']<10 and s['load']<.95*s['cpus'])


def log(root,**fields):
    t=time.monotonic()
    with (root/'resources.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=time.time(),**fields))+'\n')
        f.flush()
        os.fsync(f.fileno())
    return time.monotonic()-t


def warm(cases,view,rows):
    global inputs
    replay.init(None)
    inputs=(cases,view,rows)
    run_chunk(0)


def run_chunk(j):
    cases,view,rows=inputs
    i=(j%23)*4
    x,u=replay.simulate(cases[i:i+4],view,rows)
    return os.getpid(),x.size,float(x.sum()),int(u.sum())


def batch(pool,cap,root,n=576):
    workers=set()
    baseline=resources(root)
    peak=baseline['pss']
    started=time.monotonic()
    output={}
    done=0
    futures={}
    it=iter(range(n))
    while done<n:
        snap=resources(root)
        peak=max(peak,snap['pss'])
        admit=room(snap,256,cap*GIB//4)
        if admit:
            for _ in range(cap-len(futures)):
                j=next(it,None)
                if j is None:
                    break
                futures[pool.submit(run_chunk,j)]=j
        if not futures:
            time.sleep(2)
            continue
        # Preserve equal workload across caps. Refill each completion without sampling /proc per chunk.
        end=time.monotonic()+1
        while futures and time.monotonic()<end:
            for f in wait(futures,timeout=1,return_when=FIRST_COMPLETED).done:
                pid,count,value,left=f.result()
                workers.add(pid)
                output[futures.pop(f)]=(count,value,left)
                done+=1
                j=next(it,None) if admit else None
                if j is not None:
                    futures[pool.submit(run_chunk,j)]=j
    seconds=time.monotonic()-started
    final=resources(root)
    result=dict(cap=cap,pids=len(workers),seconds=seconds,orders=sum(r[0] for r in output.values()),
                peak_pss=max(peak,final['pss']),iowait=(final['iowait']-baseline['iowait'])/max(1,final['ticks']-baseline['ticks']),
                queue_bound=cap,write_s=log(root,stage='sample',cap=cap,snapshot=final))
    result['rate']=result['orders']/seconds
    log(root,stage='batch',**result)
    print(result,flush=True)
    return result,output


def calibrate(root):
    data=read(root/'verified.json')
    index=data['index'][V]['ETF']
    day=index['days'][1]
    ctx=context()
    with ProcessPoolExecutor(1,mp_context=ctx,initializer=replay.init,initargs=(ctx.Semaphore(1),)) as prep:
        cases,view,info=prep.submit(replay.prepare,'ETF',day,index['receipts'][day]).result()
    rows=[data['pools']['ETF']['baseline']]
    for g in data['pools']['ETF']['groups']:
        if g['specs'][0]['source_kind']=='P1':
            rows.append(g['specs'][0])
    require(len(cases)==92 and len(rows)==22,'probe size')
    rates={}
    warm(cases,view,rows)
    serial=[run_chunk(i)[1:] for i in range(23)]
    ref={j:serial[j%23] for j in range(576)}
    chosen=48
    with ProcessPoolExecutor(96,mp_context=ctx,initializer=warm,initargs=(cases,view,rows)) as pool:
        for cap in LEVELS:
            while not room(resources(root),256,cap*GIB):
                time.sleep(3)
            jobs=[pool.submit(run_chunk,j) for j in range(cap)]
            for f in jobs:
                f.result()
            samples=[]
            for _ in range(2):
                metrics,values=batch(pool,cap,root)
                require(values==ref,'parallel economic mismatch')
                samples.append(metrics)
            rates[cap]=sum(v['orders'] for v in samples)/sum(v['seconds'] for v in samples)
            if cap>48 and rates[cap]<rates[chosen]*1.1:
                break
            chosen=cap
    write(root/'capacity.json',dict(rates=rates,chosen=chosen,source=sha(Path(__file__)),input=info,serial_equal=True))


if __name__=='__main__':
    calibrate(Path(sys.argv[1]))
