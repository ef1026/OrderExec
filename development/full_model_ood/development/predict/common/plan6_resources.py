"""Read-only resource counters for owned workers and shared GPU headroom."""
import csv
import os
from pathlib import Path
import subprocess
import time


def process_counters(pid):
    folder = Path("/proc")/str(pid)
    try:
        # The command field may contain spaces or parentheses.
        stat = (folder/"stat").read_text().rsplit(")", 1)[1].split()
        result = {"pid": pid, "start_ticks": int(stat[19]), "cpu_user_ticks": int(stat[11]),
                "cpu_system_ticks": int(stat[12]), "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
                "rss_bytes": int(stat[21])*os.sysconf("SC_PAGE_SIZE"), "threads": int(stat[17])}
    except (FileNotFoundError, ProcessLookupError):
        return {"pid": pid, "exited_during_sample": True}
    try:
        io = {key: int(value) for key, value in (line.split(":") for line in (folder/"io").read_text().splitlines())}
        result.update(read_bytes=io["read_bytes"], write_bytes=io["write_bytes"],
                      read_chars=io["rchar"], write_chars=io["wchar"])
    except (FileNotFoundError, ProcessLookupError, PermissionError) as error:
        # IO access can disappear during worker exit. Preserve the independently
        # read RSS for the memory guard; missing IO counters are never zero use.
        result.update(read_bytes=None, write_bytes=None, read_chars=None, write_chars=None,
                      io_telemetry_error=repr(error))
    return result


def parse_gpu_inventory(output):
    values = []
    for row in csv.reader(output.strip().splitlines()):
        if len(row) != 7:
            raise ValueError("unexpected GPU inventory fields")
        index, uuid, name, used, total, compute, memory = [v.strip() for v in row]
        values.append({"index": int(index), "uuid": uuid, "name": name,
                       "used_bytes": int(used)*1024**2, "total_bytes": int(total)*1024**2,
                       "compute_utilization_percent": int(compute) if compute.isdigit() else None,
                       "memory_utilization_percent": int(memory) if memory.isdigit() else None})
    return values


def resource_observations(active):
    workers = {task: process_counters(item["process"].pid) for task, item in active.items()}
    result = {"sample_time_ns": time.time_ns(), "workers": workers,
              "worker_rss_sum_bytes": sum(v.get("rss_bytes", 0) for v in workers.values()),
              "host_load_average": list(os.getloadavg()), "host_logical_cpus": os.cpu_count(),
              "gpu_values_describe_shared_devices_not_only_our_workers": True}
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,utilization.memory",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
        result["gpus"] = parse_gpu_inventory(output.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        # The scheduler's independent resource guard still controls admission.
        # A missing telemetry sample is visible, never represented as zero use.
        result["gpu_telemetry_error"] = repr(error)
    return result
