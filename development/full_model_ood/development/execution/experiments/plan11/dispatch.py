"""Plan9 dispatch loop with the final 96-worker fit budgets and Plan11 stage limits."""
from ..plan9.dispatch import Queue, allowed, capacity, GIB
from ..plan9 import workers
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
import json
import time


class StageQueue(Queue):
    def submit(self,phase,fn,jobs,worker_gib,ceiling,reserve):
        if fn is workers.fit_one and not phase.startswith("smoke"):
            worker_gib={"fit_D1":1.8,"fit_D2":2.0,"fit_D3":2.4,"fit_D4":2.8,
                        "fit_D5":3.2,"fit_D6":3.7}[phase]
            ceiling=96
        pending=iter(jobs)
        first=next(pending,None)
        if first is None:
            return
        max_workers=min(ceiling,self.max_workers)
        if hasattr(jobs,"__len__"):
            max_workers=min(max_workers,len(jobs))
        levels=([48,64,80,96] if fn is workers.fit_one else
                [16,24] if phase=="OOF" or phase.startswith("inference_") else
                [48] if fn is workers.replay else [8,16,24])
        levels=sorted(set(min(max_workers,v) for v in levels))
        level=levels[0]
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
                fast=(snap["available"]+snap["project_bytes"]>=.2*snap["total"]+384*GIB
                      and snap["io_stall"]<5 and snap["load"]<.75*snap["cpu_count"])
                headroom=min((384 if fast else 256)*GIB-snap["project_bytes"],
                             snap["available"]-.2*snap["total"])
                headroom-=sum(max(0,1-(time.monotonic()-t)/20)*worker_gib*GIB for t in slots.values())
                n=min(n,len(slots)+max(0,int((headroom-12*GIB)//(worker_gib*GIB))))
                stalled=stalled+1 if snap['io_stall']>10 else 0
                if stalled>=2:
                    level=levels[max(0,levels.index(level)-1)]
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
                    if fast and (rate is None or throughput>=rate*1.1):
                        level=levels[min(levels.index(level)+1,len(levels)-1)]
                        rounds=0
                    elif rate is not None and throughput<rate*1.1:
                        rounds+=1
                        if rounds>=2:
                            level=levels[max(0,levels.index(level)-1)]
                            rounds=0
                    completed,rate,prior=0,throughput,now

