"""Run-local admission change. All model, worker and data functions from the pinned project."""
from development.execution.experiments.plan9 import run as R,dispatch as D,overlap as O
from pathlib import Path
import inspect,textwrap,time,sys,json,os,fcntl
E=R.RUNS/'execution_plan9_20261213_02'
S=E/'scheduling'
P=R.PREDICT/'predict_plan9_20261213_01'
SMOKE=R.RUNS/'execution_plan9_20261213_07_smoke'

def adapt(fn,*changes):
    source=textwrap.dedent(inspect.getsource(fn))
    for a,b in changes:
        assert source.count(a)==1,a
        source=source.replace(a,b)
    namespace=fn.__globals__
    temp={}
    exec(compile(source,str(Path(__file__))+'/'+fn.__name__,'exec'),namespace,temp)
    return temp[fn.__name__]

def fit_queue():
    return adapt(D.Queue.submit,
        ('level=min(max_workers,8 if self.max_workers>16 else 4)','level=min(max_workers,48,len(jobs))'),
        ('max_workers=min(ceiling,self.max_workers)','max_workers=min(ceiling,self.max_workers,len(jobs))'),
        ('if completed>=2*level:', 'if completed>=16:'),
        ('if rate is None or (throughput>=rate*1.1 and snap[\'io_stall\']<5):',
         "if snap['io_stall']<5 and snap['load']<.75*snap['cpu_count'] and snap['project_bytes']<368*GIB:"),
        ('level=min(max_workers,level*2 if level<16 else level+8)','level=min(max_workers,level+16)'),
        ('elif throughput<rate*.9:',"elif snap['io_stall']>=10 or snap['load']>.90*snap['cpu_count']:"),
        ('if len(slots)>before or n==0:', 'if len(slots)>before or n==0:\n                if not before or before<=level-8:print("admission",phase,len(slots),level,round(snap["project_bytes"]/GIB,1),flush=True)'),
        ('headroom=min(384*GIB-snap[\'project_bytes\'],snap[\'available\']-.2*snap[\'total\'])',
         """fast=snap['available']+snap['project_bytes']>=.2*snap['total']+384*GIB and snap['io_stall']<5 and snap['load']<.75*snap['cpu_count']
            headroom=min((384 if fast else 256)*GIB-snap['project_bytes'],snap['available']-.2*snap['total'])
            # Allow for new processes that are still importing their libraries or loading the window.
            headroom-=sum(max(0,1-(time.monotonic()-t)/20)*worker_gib*GIB for t in slots.values())"""))

class Queue96(D.Queue):
    fit_submit=fit_queue()
    def submit(self,phase,fn,jobs,worker_gib,ceiling,reserve):
        if phase.startswith('OOF_'):
            left=[]
            for job in jobs:
                root,pr,ram,split,sym,day,fold,stage=job
                k=sym+'/'+day
                if k not in self.cut['receipts']:
                    left.append(job)
                    continue
                saved=Path(self.cut['base'])/k
                target=ram/k
                path='parents/'+k
                item=R.read(root/'references/accepted'/sym/(fold+'.json'))
                O.verify_day(root,path,item['forecast'],day,sym,fold,R.sha(root/'manifest.json'))
                if ([R.sha(saved/'ordinary'),R.sha(root/path/'complete.json')]!=self.cut['receipts'][k] or
                    any(not (saved/f).samefile(target/f) for f in ('cases','e0')) or
                    (saved/'ordinary').resolve()!=saved/'ordinary'):
                    raise ValueError('OOF handover mismatch')
                os.link(saved/'ordinary',target/'ordinary')
            print('handover',phase,'verified',len(jobs)-len(left),'remaining',len(left),flush=True)
            jobs=left
        if not phase.startswith('fit_'):
            return super().submit(phase,fn,jobs,worker_gib,ceiling,reserve)
        assert ceiling==96 and self.max_workers==96 and fn is R.workers.fit_one
        pending=[]
        for job in jobs:
            root,ram,days,spec,contract,shared=job
            rel=spec['folder']
            if (root/rel/'complete.json').exists():
                if R.verify(root,rel,contract)['result']['fit_id']!=spec['fit_id']:
                    raise ValueError('wrong prior fit')
            else:pending.append(job)
        print('fit queue',phase,jobs[0][3]['symbol'],'reused',len(jobs)-len(pending),'pending',len(pending),flush=True)
        if not pending:return
        need=dict(fit_D1=1.8,fit_D2=2.0,fit_D3=2.4,fit_D4=2.8,fit_D5=3.2,fit_D6=3.7)
        return self.fit_submit(phase,fn,pending,need[phase],ceiling,reserve)

def main():
    R.Queue=Queue96
    R.fit_window=adapt(R.fit_window,('else 6,64,room)','else 6,96,room)'))
    start=adapt(R.main,('32,48,64),default=64','32,48,64,96),default=64'))
    assert R.sha(E/'manifest.json')=='405306926f2aa3059b0f7285dde45ac7f26959149755b2a5529e7aaed1afb8a7'
    manifest,reg=R.artifacts.setup(E,P,SMOKE,128,True)
    assert len(reg['fits'])==9954 and manifest['sources']==R.artifacts.files()
    print('pinned source and formal contract verified',R.sha(E/'manifest.json'),flush=True)
    if '--check' in sys.argv:return
    cut=R.read(S/'cut96.json')
    assert cut['manifest']==R.sha(E/'manifest.json') and cut['fit_count']==1659 and cut['source']==R.sha(S/'close96.py')
    assert not Path('/proc/4096716').exists()
    Queue96.cut=cut
    assert sys.argv[1:]==[E.name,'--predict',P.name,'--smoke',SMOKE.name,'--rolling','--batch','128','--workers','96','--writers','1','--preparation','execution_plan9_20261213_01','--resume']
    R.write(S/f'dispatch96_{os.getpid()}.json',dict(start=time.time(),pid=os.getpid(),previous=4096716,
        argv=sys.argv,sha256=R.sha(Path(__file__)),cut=R.sha(S/'cut96.json'),manifest=R.sha(E/'manifest.json'),
        initial=48,maximum=96,increment=16,fit_only=True,writers=1))
    start()

if __name__=='__main__':main()

