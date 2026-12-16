"""Plan8 run partitions. Advisory claims are released by the OS, never by deleting a lock."""
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import traceback

from .plan8_registry import read, sha, digest


def _now():
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=1)
def _process_start(pid):
    return subprocess.check_output(["ps", "-o", "lstart=", "-p", str(pid)], text=True).strip()


def write(path, obj):
    """Publish a complete JSON file once, refusing an existing name even in a race."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.link(f.name, path)
        finally:
            os.unlink(f.name)


def _partition(root, relative):
    p = Path(relative)
    if not p.parts or p.is_absolute() or ".." in p.parts or p.as_posix() != relative:
        raise ValueError(f"invalid partition path: {relative}")
    if p.parts[0] == "logs" or p.parts[:2] == ("audit", "failed"):
        raise ValueError("attempt logs and failed evidence are not result partitions")
    current = root
    for part in p.parts:
        current = current/part
        if current.is_symlink():
            raise ValueError(f"symlink in partition: {current}")
    return current


def _inventory(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in output: {path}")
        if path.is_dir() or path == folder/"complete.json":
            continue
        if not path.is_file():
            raise ValueError(f"unsupported file: {path}")
        attrs = dict(bytes=path.stat().st_size, sha256=sha(path))
        if path.suffix == ".parquet":
            from pyarrow.parquet import ParquetFile
            with ParquetFile(path) as table:
                attrs.update(rows=table.metadata.num_rows, columns=table.schema.names,
                             schema_sha256=digest(str(table.schema_arrow)))
        files[path.relative_to(folder).as_posix()] = attrs
    return files


def _upstream(root, inputs):
    # A scheduler verifies each partition once. Here only its direct receipt is re-hashed.
    for key, expected in inputs.get("upstream", {}).items():
        receipt = _partition(root, key)/"complete.json"
        if receipt.is_symlink() or not receipt.is_file() or sha(receipt) != expected:
            raise ValueError(f"upstream receipt changed: {key}")


def verify(root, relative, inputs=None):
    folder = _partition(root, relative)
    receipt = folder/"complete.json"
    if not receipt.is_file() or receipt.is_symlink():
        raise ValueError(f"missing receipt: {relative}")
    meta = read(receipt)
    json.dumps(meta, allow_nan=False)
    if (not isinstance(meta, dict) or meta.get("relative") != relative
            or meta.get("run_id") != root.name or not isinstance(meta.get("inputs"), dict)
            or not isinstance(meta.get("result"), dict) or not meta.get("attempt")
            or meta.get("input_sha256") != digest(meta["inputs"])):
        raise ValueError(f"invalid receipt: {relative}")
    if inputs is not None and meta["input_sha256"] != digest(inputs):
        raise ValueError(f"partition identity mismatch: {relative}")
    _upstream(root, meta["inputs"])
    if _inventory(folder) != meta.get("files"):
        raise ValueError(f"partition files changed: {relative}")
    return meta


def _frozen(root, relative):
    if (root/"complete.json").exists():
        return True
    reviewed = (root/"review.lock.json").exists()
    if reviewed and relative.startswith(
            ("daily/execution_validation/", "analysis/execution_validation")):
        return True
    if relative.startswith("cache/"):
        day = relative.rsplit("/", 1)[-1]
        return reviewed and day < "2026-01" or (root/"freeze.json").exists() and day < "2025-10"
    return (root/"freeze.json").exists() and relative.startswith(("fit/", "parents/"))


def _archive(root, task, attempt, relative, path, reason):
    backup = root/"audit"/"failed"/task/attempt
    target = backup/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    path.rename(target)
    write(backup/"failure.json", dict(relative=relative, failed_at=_now(), reason=reason))


def publish(root, relative, inputs, produce):
    """Claim one logical partition, validate previous work or publish from a private directory."""
    folder = _partition(root, relative)
    inputs = json.loads(json.dumps(inputs, allow_nan=False))
    task = digest(relative)[:24]
    logs = root/"logs"/task
    logs.mkdir(parents=True, exist_ok=True)
    with (logs/"claim.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _upstream(root, inputs)
        previous = sorted(logs.glob("attempt_*"))
        if folder.exists():
            try:
                meta = verify(root, relative)
            except ValueError as exc:
                if _frozen(root, relative):
                    raise ValueError(f"damaged frozen partition requires repair run: {relative}") from exc
                attempt = previous[-1].name if previous else "attempt_000"
                _archive(root, task, attempt, relative, folder, str(exc))
            else:
                if meta["input_sha256"] != digest(inputs):
                    raise ValueError(f"partition identity mismatch: {relative}")
                return meta
        if (root/"complete.json").exists() or (previous and _frozen(root, relative)):
            raise ValueError(f"missing frozen partition requires repair run: {relative}")
        for old in previous:
            if (old/"staging").exists():
                _archive(root, task, old.name, relative, old/"staging", "interrupted before rename")
        attempt = f"attempt_{len(previous)+1:03d}"
        log = logs/attempt
        log.mkdir()
        stage = log/"staging"
        claim = dict(run_id=root.name, relative=relative, task_id=task, attempt=attempt,
                     started_at=_now(), host=socket.gethostname(), pid=os.getpid(),
                     process_started=_process_start(os.getpid()), input_sha256=digest(inputs))
        write(log/"claim.json", claim)
        renamed = False
        try:
            stage.mkdir()
            result = produce(stage)
            if not isinstance(result, dict) or (stage/"complete.json").exists():
                raise ValueError("producer must return a dict and leave complete.json to publish")
            files = _inventory(stage)
            _upstream(root, inputs)
            meta = dict(claim, inputs=inputs, files=files, result=result, finished_at=_now())
            folder.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(folder)
            renamed = True
            write(folder/"complete.json", meta)
        except BaseException:
            reason = traceback.format_exc()
            write(log/"exit.json", dict(finished_at=_now(), status="failed", error=reason))
            path = folder if renamed else stage
            if path.exists():
                _archive(root, task, attempt, relative, path, reason)
            raise
        write(log/"exit.json", dict(finished_at=_now(), status="success", receipt_sha256=sha(folder/"complete.json")))
        return read(folder/"complete.json")
