"""Plan9-style transfer of this run's dispatcher only. Never signal a model worker."""
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time
from .market import sha
from .predict import run_path,BASE
from ...common.partitions import verify,write


class Existing:
    def __init__(self,pid,output):
        self.pid=pid
        self.source=Path('/proc')/str(pid)/'stat'
        self.start=self.source.read_text().split()[21]
        self.output=output

    def poll(self):
        try:
            v=self.source.read_text().split()
            if v[21]==self.start and v[2]!='Z':
                return None
        except (ProcessLookupError,FileNotFoundError):
            pass
        return 0 if self.output.is_file() else 1


def check(pid,name,smoke,tmp,log):
    src=Path('/proc')/str(pid)
    assert src.stat().st_uid==os.getuid() and (src/'cwd').resolve()==Path.cwd()
    assert os.getpgid(pid)==pid and os.getsid(pid)==pid
    assert (src/'cmdline').read_bytes().decode().split(chr(0))==[sys.executable,'-Bu','-m',
            'development.execution.experiments.plan11.schedule',name,smoke,str(tmp),'']
    assert (src/'fd/3').samefile(BASE/'plan11.lock')
    events=[json.loads(l) for l in log.read_text().splitlines()]
    assert events[0]['pid']==pid and events[0]['run']==name and events[0]['tmp']==str(tmp)
    assert events[0]['scheduler']==sha(log.parent/'initial.py')
    assert all('released' not in a for a in events)
    claims={a['pid']:a for a in events if a.get('action')=='fit'}
    assert len(claims)==sum(a.get('action')=='fit' for a in events)
    adopted={}
    for i in (src/f'task/{pid}/children').read_text().split():
        p=Path('/proc')/i
        if not p.exists() or (p/'stat').read_text().split()[2]=='Z':continue
        a=claims[int(i)]
        x,f,s=a['job']
        assert os.getpgid(int(i))==pid and (p/'cwd').resolve()==Path.cwd()
        assert (p/'cmdline').read_bytes().decode().split(chr(0))==[sys.executable,'-Bu','-m',
            'development.execution.experiments.plan11.predict',x,name,'fit',f,str(tmp/x/f),s,'']
        output=run_path(x,name)/f'models/IM/{f}/{s}/complete.json'
        assert (x,f,s) not in adopted
        adopted[x,f,s]=dict(proc=Existing(int(i),output),card=a['card'],action='fit',
                            start=time.monotonic()-(time.time()-a['time']),path=Path(a['log']))
    for a in claims.values():
        x,f,s=a['job']
        if (x,f,s) not in adopted:
            root=run_path(x,name)
            proof=verify(root,f'models/IM/{f}/{s}')
            assert proof['pid']==a['pid'] and proof['inputs']['manifest']==sha(root/'manifest.json')
    return adopted,next(a['cap'] for a in reversed(events) if 'cap' in a)


def take(pid,name,smoke,tmp,log,lock):
    previous=log.parent/'initial.py'
    proc=Path('/proc')/str(pid)
    for _ in range(100):
        if (proc/'wchan').read_text().strip()=='hrtimer_nanosleep':
            break
        time.sleep(.1)
    else:raise RuntimeError('dispatcher is not at a scheduling boundary')
    check(pid,name,smoke,tmp,log)
    os.kill(pid,signal.SIGSTOP)
    try:
        time.sleep(.25)
        assert (proc/'stat').read_text().split()[2]=='T'
        active,cap=check(pid,name,smoke,tmp,log)
        assert active
        write(log.parent/'handoff.json',dict(prior=pid,controller=os.getpid(),initial=sha(previous),
              replacement=sha(Path(__file__).with_name('schedule.py')),transfer=sha(__file__),
              active={str(a['proc'].pid):list(k) for k,a in active.items()},time=time.time()))
        # Only the verified dispatcher is retired. Its children write their original receipts.
        os.kill(pid,signal.SIGTERM)
    finally:
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    fcntl.flock(lock,fcntl.LOCK_EX)
    print('adopted workers',len(active),'cap',cap,flush=True)
    return active,cap


def recover(name,tmp,folder):
    """Reattach logged, live model workers while holding the sole scheduler lock."""
    events=[json.loads(l) for f in sorted(folder.glob('*.jsonl')) for l in f.read_text().splitlines() if l]
    claims={a['pid']:a for a in events if a.get('action')=='fit'}
    cap=next((a['cap'] for a in reversed(events) if 'cap' in a),32)
    active={}
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if proc.stat().st_uid!=os.getuid(): continue
            args=proc.read_bytes().split(bytes([0]))
            if len(args)<7 or args[3]!=b'development.execution.experiments.plan11.predict' or args[5]!=name.encode():continue
            pid=int(proc.parent.name)
            a=claims[pid]
            x,f,s=a['job']
            assert args[4:]==[v.encode() for v in (x,name,'fit',f,str(tmp/x/f),s,'')]
            assert (proc.parent/'cwd').resolve()==Path.cwd() and (x,f,s) not in active
            output=run_path(x,name)/f'models/IM/{f}/{s}/complete.json'
            active[x,f,s]=dict(proc=Existing(pid,output),card=a['card'],action='fit',
                        start=time.monotonic()-(time.time()-a['time']),path=Path(a['log']))
        except (ProcessLookupError,FileNotFoundError):
            continue
    print('live training workers',len(active),'cap',cap,flush=True)
    return active,cap
