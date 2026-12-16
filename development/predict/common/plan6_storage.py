"""Single-writer partitions with verified reuse and preserved failed attempts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def json_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def verify_partition(folder, identity=None):
    folder = Path(folder)
    meta = json.loads((folder/"complete.json").read_text())
    if identity is not None and meta["identity"] != identity:
        raise ValueError(f"partition identity mismatch: {folder}")
    for name, spec in meta["files"].items():
        path = folder/meta["attempt"]/name
        if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
            raise ValueError(f"partition integrity failure: {path}")
    return meta


class PartitionWriter:
    def __init__(self, folder, identity, free_floor=10*1024**3):
        self.folder, self.identity = Path(folder), identity
        self.free_floor = free_floor
        self.committed = False

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder/"complete.json").exists():
            raise FileExistsError("completed partition must be verified and reused")
        lock = self.folder/"writer.json"
        if lock.exists():
            owner = json.loads(lock.read_text())
            if owner["hostname"] != socket.gethostname():
                raise RuntimeError("partition lock belongs to another host")
            try:
                os.kill(owner["pid"], 0)
            except ProcessLookupError:
                lock.rename(self.folder/f"abandoned_writer_{time.time_ns()}.json")
            else:
                raise RuntimeError(f"partition writer is still alive: {owner['pid']}")
        json_new(lock, {"pid": os.getpid(), "hostname": socket.gethostname(), "started_ns": time.time_ns()})
        attempt = max([int(p.name.split("_")[1]) for p in self.folder.glob("attempt_*")], default=0)+1
        self.path = self.folder/f"attempt_{attempt:04d}"
        self.path.mkdir(exist_ok=False)
        return self

    def npz(self, name, arrays):
        required = sum(value.nbytes for value in arrays.values())+1024**2
        if shutil.disk_usage(self.folder).free-required < self.free_floor:
            raise OSError("write would cross the 10 GiB /data1 free-space floor")
        path = self.path/name
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        with np.load(path, allow_pickle=False) as loaded:
            if set(loaded.files) != set(arrays):
                raise ValueError("partition array inventory differs")
            for key, value in arrays.items():
                np.testing.assert_array_equal(loaded[key], value)

    def commit(self, extra=None):
        files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
                 for p in sorted(self.path.iterdir()) if p.is_file()}
        if not files:
            raise ValueError("empty partition")
        meta = {"identity": self.identity, "attempt": self.path.name, "files": files, **(extra or {})}
        temporary = self.path/"commit.json"
        json_new(temporary, meta)
        if (self.folder/"complete.json").exists():
            raise FileExistsError("another writer committed this partition")
        os.replace(temporary, self.folder/"complete.json")
        self.committed = True
        return meta

    def __exit__(self, kind, error, traceback):
        if not self.committed:
            json_new(self.path/"failure.json", {"exception": repr(error), "time_ns": time.time_ns()})
        (self.folder/"writer.json").unlink()
        if kind is None and not self.committed:
            raise RuntimeError("writer exited without commit")
