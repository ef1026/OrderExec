"""Hardlink identical immutable daily datasets while preserving both historical paths."""
import argparse
import json
import os
from pathlib import Path
import stat

from deduplicate_datasets import apply,digest


def inventory(left,right):
    entries,manifests=[],{}
    for source_manifest in sorted(left.glob('*/*/manifest.json')):
        target_manifest=right/source_manifest.relative_to(left)
        a,b=[json.loads(p.read_text()) for p in (source_manifest,target_manifest)]
        manifests.update({str(p):digest(p) for p in (source_manifest,target_manifest)})
        target_days={r['day']:r for r in b['days']}
        for item in a['days']:
            day=item['day'];expected=item['source_sha256']
            if day not in target_days or target_days[day]['source_sha256']!=expected:continue
            if len(day)!=10 or any(c not in '0123456789-' for c in day):raise ValueError('Invalid day filename')
            source,target=(p.parent/'days'/f'{day}.npz' for p in (source_manifest,target_manifest))
            if source.is_symlink() or target.is_symlink():raise ValueError('Symlinks are ineligible')
            x,y=source.stat(),target.stat()
            if (not stat.S_ISREG(x.st_mode) or not stat.S_ISREG(y.st_mode) or x.st_dev!=y.st_dev
                    or x.st_uid!=os.geteuid() or y.st_uid!=os.geteuid()):raise ValueError('Expected owned regular files on one filesystem')
            if x.st_size!=y.st_size or digest(source)!=expected or digest(target)!=expected:
                raise ValueError('Current daily bytes differ from historical manifests')
            for path in (source.with_suffix('.json'),target.with_suffix('.json')):
                if json.loads(path.read_text())['sha256']!=expected:raise ValueError('Daily receipt differs')
                manifests[str(path)]=digest(path)
            entries.append({'source':str(source),'target':str(target),'sha256':expected,'bytes':x.st_size,
                'source_inode':x.st_ino,'target_inode':y.st_ino,'device':x.st_dev,
                'source_mode':stat.S_IMODE(x.st_mode),'target_mode':stat.S_IMODE(y.st_mode),
                'target_links':y.st_nlink,'target_allocated_bytes':y.st_blocks*512})
    if not entries:raise ValueError('No eligible daily data')
    return entries,manifests


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    shared=args.root.resolve()/'development/predict/runs/shared'
    entries,manifests=inventory(shared/'decoupled_20261205_01/datasets',shared/'decoupled_20261205_03/datasets')
    if args.apply:
        released=apply(entries,manifests,args.output.resolve())
        print(json.dumps({'passed':True,'daily_files':len(entries),'released_allocated_bytes':released,'source_sha256':digest(Path(__file__))}),flush=True)
    else:print(json.dumps({'daily_files':len(entries),'eligible_bytes':sum(e['bytes'] for e in entries if e['source_inode']!=e['target_inode'])}),flush=True)


if __name__=='__main__':main()
