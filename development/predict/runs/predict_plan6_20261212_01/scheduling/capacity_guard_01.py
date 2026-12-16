"""Guard only the current capacity-measurement process tree; exit with it."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

parent = 1661752
run = next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_01'
expected = b'development.predict.common.plan6_capacity_probe'
log = run/'audit/capacity_fit_01/guard_samples.jsonl'
while True:
    command = Path(f'/proc/{parent}/cmdline')
    try:
        own_process = expected in command.read_bytes() and command.stat().st_uid == os.getuid()
    except FileNotFoundError:
        own_process = False
    if not own_process:
        break
    values = {line.split(':')[0]: int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    free = shutil.disk_usage(run).free
    stop = free < 12*1024**3 or values['MemAvailable'] < values['MemTotal']*.2
    record = {'time_ns': time.time_ns(), 'data1_free_bytes': free, 'host_available_bytes': values['MemAvailable'], 'resource_stop': stop}
    with log.open('a') as stream:
        stream.write(json.dumps(record)+'\n')
    if stop:
        result = subprocess.run(['ps', '--ppid', str(parent), '-o', 'pid='], capture_output=True, text=True, check=True)
        for pid in [int(p) for p in result.stdout.split()]+[parent]:
            try:
                if Path(f'/proc/{pid}').stat().st_uid == os.getuid():
                    os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        with (run/'audit/capacity_fit_01/resource_stop.json').open('x') as stream:
            json.dump(record, stream, indent=2)
        break
    time.sleep(10)
