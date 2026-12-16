"""Wait for a published D1 boundary. Never signal a worker performing a job."""
import time,sys,os,signal,fcntl,json,hashlib,subprocess
from pathlib import Path
e=Path('development/execution/runs/execution_plan9_20261213_02')
d=e/'scheduling'
p=4096716
old=Path('/proc')/str(p)
def check():
    assert old.joinpath('stat').read_text().split()[21]=='456365490' and os.getpgid(p)==p
    assert b'development.execution.experiments.plan9.run\0execution_plan9_20261213_02\0' in old.joinpath('cmdline').read_bytes()
    assert (e/'scheduler.lock').stat().st_ino==171982982
def children():
    return [int(n) for t in (old/'task').glob('*/children') for n in t.read_text().split()]
def sig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def info(*args):print(time.strftime('%F %T'),*args,flush=True)
check()
assert not (d/'cut96.json').exists()
info('waiting on D1')
while True:
    check()
    n=(d/'usage.jsonl').read_bytes().count(b'"phase": "fit_D1"')
    if n==1659:break
    assert n<1659
    time.sleep(.3 if n<1656 else .05)
check()
assert b'fit_D2' not in (d/'dispatch.jsonl').read_bytes()
os.kill(p,signal.SIGSTOP)
try:
    info('D1 published, closing admissions, waiting for any active OOF workers')
    time.sleep(1)
    assert old.joinpath('stat').read_text().split()[2]=='T'
    assert len(list((e/'fit').glob('*/*/*/training.json')))==1659
    deadline=time.monotonic()+650
    idle=0
    while idle<6:
        assert time.monotonic()<deadline
        current=[]
        for pid in children():
            try:
                r=Path('/proc')/str(pid)
                status=(r/'stat').read_text().split()[2]
                if status=='Z':continue
                assert os.getpgid(pid)==p
                current.append((pid,status,(r/'wchan').read_text()))
            except (FileNotFoundError,ProcessLookupError):continue
        busy=[v for v in current if v[1]!='S' or v[2] not in ('pipe_read','futex_wait_queue_me','do_poll.constprop.0','do_epoll_wait','do_poll')]
        if busy or any((e/'logs').glob('*/attempt_*/staging')):idle=0
        else:idle+=1
        if int(time.time())%30==0:info('working',busy[:4],'total',len(busy))
        time.sleep(1)
    check()
    base=Path('/dev/shm/execution_plan9_20261213_02_vwm1urf9')
    assert base.resolve()==base and base.stat().st_uid==os.getuid() and not base.stat().st_mode&0o077
    entries={}
    for f in base.glob('*/*/ordinary'):
        sym,day,name=f.relative_to(base).parts
        assert sym in ('IM','ETF') and not f.is_symlink()
        receipt=e/'parents'/sym/day/'complete.json'
        assert receipt.is_file()
        entries[sym+'/'+day]=[sig(f),sig(receipt)]
    assert len(entries)==len(list((e/'parents').glob('*/*/complete.json')))
    info('verified all in-flight writers drained',len(entries),'OOF days')
    data=dict(previous=p,base=str(base),receipts=entries,manifest=sig(e/'manifest.json'),fit_count=n,cut=time.time(),source=sig(Path(__file__)))
    with (d/'cut96.json').open('x') as f:json.dump(data,f)
    os.kill(p,signal.SIGTERM)
finally:
    try:os.kill(p,signal.SIGCONT)
    except ProcessLookupError:pass
time.sleep(3)
assert not old.exists()
with (e/'scheduler.lock').open('r') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
info('old leader exited, lock free')

