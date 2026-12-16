"""CPU-only plan8 scheduling. Account for live plan6 reservations before dispatch."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from .plan8_registry import read, sha

GIB = 1024**3


def plan6():
    processes = subprocess.check_output(['ps','-eo','pid=,args='],text=True).splitlines()
    live = [line for line in processes if 'development.predict.run_plan6 worker --run ' in line
            and 'python' in line.split()[1]]
    schedulers = [line for line in processes if '/run_plan6_core.py --run ' in line
                  and 'python' in line.split()[1]]
    if not live and not schedulers:
        return dict(cpu=0,ram=0,disk=0,active=0,pending=0)
    if len(schedulers)!=1:
        return dict(cpu=4,ram=128*GIB,disk=0,active=len(live),pending=None,unknown=True)
    args = schedulers[0].split()
    root = Path(args[args.index('--run')+1])
    scope = Path(args[args.index('--scope')+1])
    scheduler = read(root/'scheduling/scheduler.lock')
    current = read(scope/'runtime.current.json')
    path = scope/current['filename']
    if str(scheduler['pid'])!=args[0] or current['sha256']!=sha(path):
        raise ValueError('inconsistent plan6 active scheduler')
    policy = read(path)['admission_overrides']
    log = root/f"scheduling/resources_{scheduler['started_ns']}.jsonl"
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-1024**2))
        latest = json.loads(f.read().splitlines()[-1])
    table = {x['task_id']:x for x in read(scope/'registry.json')}
    active = set(latest['active'])|{x.split('--task ')[1].split()[0] for x in live}
    disk = policy['task_write_reservation_bytes']
    reserved = sum(disk['forest' if table[k]['family'] in ('extra_trees','random_forest') else 'other']
                   for k in active)
    cpu = sum(latest['physical_gpu_assignment'].get(k) is None for k in active)
    return dict(active=len(active),cpu=cpu,ram=latest['ram_reserved_bytes'],disk=reserved,
                pending=latest['pending'],policy=current['sha256'],scheduler_pid=scheduler['pid'],
                age_s=round((time.time_ns()-latest['time_ns'])/1e9,1))


def available(snapshot, projected, workers, worker_ram):
    shared = snapshot['plan6']
    usable = min(4-shared['cpu'],workers)
    if shared.get('unknown') or shared.get('age_s',0)>120:
        return 0
    while usable>0 and (shared['ram']+usable*worker_ram>128*GIB or
                       snapshot['available']-shared['ram']-usable*worker_ram < snapshot['total']*.2):
        usable -= 1
    if snapshot['disk']-shared['disk']-projected<10*GIB:
        return 0
    return max(0,usable)


def resources(root):
    mem = {line.split(':')[0]:int(line.split()[1])*1024 for line in
           Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','MemTotal:'))}
    return dict(time_ns=time.time_ns(),plan6=plan6(),disk=shutil.disk_usage(root).free,
                available=mem['MemAvailable'],total=mem['MemTotal'],pid=os.getpid())


def capacity(root,projected,workers,worker_ram,phase):
    try:
        snapshot = resources(root)
        n = available(snapshot,projected,workers,worker_ram)
    except (ValueError,KeyError,OSError,IndexError) as exc:
        n,snapshot = 0,dict(time_ns=time.time_ns(),error=str(exc))
    log = root/'scheduling/resources.jsonl'
    log.parent.mkdir(exist_ok=True)
    with log.open('a') as f:
        f.write(json.dumps(dict(snapshot,phase=phase,projected=projected,admitted=n))+'\n')
    return n

