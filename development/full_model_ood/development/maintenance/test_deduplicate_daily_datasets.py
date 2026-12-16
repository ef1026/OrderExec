import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deduplicate_daily_datasets import inventory
from deduplicate_datasets import apply,digest


class DailyDedup(unittest.TestCase):
    def fixture(self,root):
        left,right=root/'left',root/'right'
        for path in (left,right):
            p=path/'IM/train/days/2023-01-03.npz';p.parent.mkdir(parents=True);p.write_bytes(b'example immutable daily bytes')
            h=digest(p)
            p.with_suffix('.json').write_text(json.dumps({'sha256':h}))
            (p.parent.parent/'manifest.json').write_text(json.dumps({'days':[{'day':'2023-01-03','source_sha256':h}]}))
        return left,right

    def test_paths_and_manifests_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);left,right=self.fixture(root);entries,manifests=inventory(left,right)
            with patch('deduplicate_datasets.reject_writers',return_value={'fixture_only':True}):apply(entries,manifests,root/'ledger')
            a,b=(Path(entries[0][k]) for k in ('source','target'))
            self.assertEqual(a.stat().st_ino,b.stat().st_ino)
            self.assertFalse(a.stat().st_mode&0o222)
            self.assertTrue(all(digest(Path(p))==h for p,h in manifests.items()))

    def test_modified_current_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            left,right=self.fixture(Path(tmp));next(right.rglob('*.npz')).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'bytes differ'):inventory(left,right)

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            left,right=self.fixture(Path(tmp));a,b=next(left.rglob('*.npz')),next(right.rglob('*.npz'))
            b.unlink();b.symlink_to(a)
            with self.assertRaisesRegex(ValueError,'Symlinks'):inventory(left,right)


if __name__=='__main__':unittest.main()
