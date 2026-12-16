"""Deduplicate immutable historical arrays without changing paths or manifests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import time


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def inventory(left, right):
    entries, manifests = [], {}
    for source_manifest in sorted(left.glob('*/*/manifest.json')):
        target_manifest = right/source_manifest.relative_to(left)
        a, b = [json.loads(p.read_text()) for p in (source_manifest, target_manifest)]
        for p in (source_manifest, target_manifest):
            manifests[str(p)] = digest(p)
        for name, expected in a['files_sha256'].items():
            if Path(name).name != name or not name.endswith('.npy'):
                raise ValueError('Only manifest-listed flat .npy files are eligible')
            if b['files_sha256'].get(name) != expected:
                continue
            source, target = source_manifest.parent/name, target_manifest.parent/name
            if source.is_symlink() or target.is_symlink():
                raise ValueError('Symlinks are not eligible')
            x, y = source.stat(), target.stat()
            if not stat.S_ISREG(x.st_mode) or not stat.S_ISREG(y.st_mode) or x.st_dev != y.st_dev:
                raise ValueError('Expected regular files on the same filesystem')
            if x.st_uid != os.geteuid() or y.st_uid != os.geteuid():
                raise ValueError('Only own historical files may be changed')
            if x.st_size != y.st_size or digest(source) != expected or digest(target) != expected:
                raise ValueError(f'Current bytes differ from historical manifests: {name}')
            entries.append({'source': str(source), 'target': str(target), 'sha256': expected,
                'bytes': x.st_size, 'source_inode': x.st_ino, 'target_inode': y.st_ino,
                'device': x.st_dev, 'source_mode': stat.S_IMODE(x.st_mode),
                'target_mode': stat.S_IMODE(y.st_mode), 'target_links': y.st_nlink,
                'target_allocated_bytes': y.st_blocks*512})
    if not entries:
        raise ValueError('No eligible arrays')
    return entries, manifests


def reject_writers(entries):
    """Read handles are safe; reject writable descriptors or shared writable maps."""
    identities = {(e['device'], e[k]) for e in entries for k in ('source_inode', 'target_inode')}
    excluded_session_helpers = []
    for proc in sorted(Path('/proc').iterdir(), key=lambda p: p.name != str(os.getpid())):
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.geteuid():
                continue
            for fd in (proc/'fd').iterdir():
                try:
                    s = fd.stat()
                    if (s.st_dev, s.st_ino) in identities:
                        flags = next(line.split()[1] for line in (proc/'fdinfo'/fd.name).read_text().splitlines() if line.startswith('flags:'))
                        if int(flags, 8) & os.O_ACCMODE != os.O_RDONLY:
                            raise RuntimeError(f'Writable descriptor: {fd}')
                except FileNotFoundError:
                    continue
            for line in (proc/'maps').read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[1][1] == 'w' and fields[1][3] == 's':
                    if any(fields[5] in (e['source'], e['target']) for e in entries):
                        raise RuntimeError(f'Shared writable mapping: {proc.name}')
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # SSH/PAM session helpers drop dumpability after authentication;
            # their data-processing child commands are still inspected.
            name = (proc/'comm').read_text().strip()
            if name not in ('sshd', '(sd-pam)'):
                raise
            excluded_session_helpers.append({'pid': int(proc.name), 'comm': name})
    return {'excluded_session_helpers': excluded_session_helpers,
            'other_uninspectable_own_processes': 0}


def apply(entries, manifests, output):
    output.mkdir(parents=True, exist_ok=False)
    write_new(output/'intent.json', {'protocol': 'immutable_array_hardlinks_v1',
        'time_ns': time.time_ns(), 'entries': entries, 'manifest_sha256': manifests})
    released = 0
    try:
        write_new(output/'writer_check.json', reject_writers(entries))
        with (output/'operations.jsonl').open('x') as journal:
            for e in entries:
                a, b = Path(e['source']), Path(e['target'])
                x, y = a.stat(), b.stat()
                if (x.st_dev, x.st_ino, y.st_ino) != (e['device'], e['source_inode'], e['target_inode']):
                    raise ValueError('File identity changed after planning')
                if digest(a) != e['sha256'] or digest(b) != e['sha256']:
                    raise ValueError('File content changed after planning')
                if x.st_ino == y.st_ino:
                    continue
                # Completed source datasets are immutable. Read-only permissions
                # also make accidental ordinary in-place rebuilds fail explicitly.
                a.chmod(stat.S_IMODE(x.st_mode) & ~0o222)
                b.chmod(stat.S_IMODE(y.st_mode) & ~0o222)
                temporary = b.with_name(b.name+'.dedup_'+output.name)
                os.link(a, temporary)
                os.replace(temporary, b)
                if a.stat().st_ino != b.stat().st_ino or digest(b) != e['sha256']:
                    raise ValueError('Post-link verification failed')
                reclaimed = e['target_allocated_bytes'] if e['target_links'] == 1 else 0
                released += reclaimed
                journal.write(json.dumps({'target': str(b), 'shared_inode': b.stat().st_ino,
                    'released_allocated_bytes': reclaimed, 'sha256': e['sha256']})+'\n')
                journal.flush(); os.fsync(journal.fileno())
        for name, expected in manifests.items():
            if digest(Path(name)) != expected:
                raise ValueError('Original manifest changed')
        write_new(output/'complete.json', {'passed': True, 'arrays_verified': len(entries),
            'released_allocated_bytes': released, 'intent_sha256': digest(output/'intent.json'),
            'operations_sha256': digest(output/'operations.jsonl'), 'logical_paths_preserved': True})
        return released
    except Exception as error:
        write_new(output/'failure.json', {'error': repr(error), 'time_ns': time.time_ns(),
            'released_allocated_bytes_before_failure': released})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    shared = args.root.resolve()/'development/predict/runs/shared'
    entries, manifests = inventory(shared/'decoupled_20261205_01/datasets', shared/'decoupled_20261205_03/datasets')
    if args.apply:
        released = apply(entries, manifests, args.output.resolve())
        print(json.dumps({'passed': True, 'released_allocated_bytes': released}))
    else:
        print(json.dumps({'arrays': len(entries), 'eligible_bytes': sum(e['bytes'] for e in entries if e['source_inode'] != e['target_inode'])}))


if __name__ == '__main__':
    main()
