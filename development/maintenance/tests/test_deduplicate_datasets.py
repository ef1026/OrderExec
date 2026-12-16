import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from development.maintenance.deduplicate_datasets import inventory, apply, digest, reject_writers


class DeduplicateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.left, self.right = self.root/'left', self.root/'right'
        for folder in (self.left, self.right):
            p = folder/'IM/train'; p.mkdir(parents=True)
            (p/'x.npy').write_bytes(b'array contents')
            (p/'manifest.json').write_text(json.dumps({'files_sha256': {'x.npy': digest(p/'x.npy')}}))

    def test_preserves_paths_bytes_manifests_and_deduplicates(self):
        entries, manifests = inventory(self.left, self.right)
        with patch('development.maintenance.deduplicate_datasets.reject_writers', return_value={}):
            freed = apply(entries, manifests, self.root/'audit')
        a, b = self.left/'IM/train/x.npy', self.right/'IM/train/x.npy'
        self.assertEqual(a.stat().st_ino, b.stat().st_ino)
        self.assertEqual(a.read_bytes(), b'array contents')
        self.assertFalse(a.stat().st_mode & 0o222)
        self.assertGreater(freed, 0)
        for p, h in manifests.items(): self.assertEqual(digest(Path(p)), h)
        second, _ = inventory(self.left, self.right)
        self.assertEqual(second[0]['source_inode'], second[0]['target_inode'])

    def test_corrupt_array_is_rejected_before_mutation(self):
        b = self.right/'IM/train/x.npy'; original = b.stat().st_ino
        b.write_bytes(b'corrupt bytes!')
        with self.assertRaises(ValueError): inventory(self.left, self.right)
        self.assertEqual(b.stat().st_ino, original)

    def test_writer_veto_preserves_arrays_and_failure_evidence(self):
        entries, manifests = inventory(self.left, self.right)
        with patch('development.maintenance.deduplicate_datasets.reject_writers', side_effect=RuntimeError('writer')):
            with self.assertRaises(RuntimeError): apply(entries, manifests, self.root/'audit')
        self.assertTrue((self.root/'audit/failure.json').exists())
        self.assertEqual((self.right/'IM/train/x.npy').stat().st_ino, entries[0]['target_inode'])

    def test_symlink_is_rejected(self):
        b = self.right/'IM/train/x.npy'; b.unlink(); b.symlink_to(self.left/'IM/train/x.npy')
        with self.assertRaises(ValueError): inventory(self.left, self.right)

    @unittest.skipUnless(Path('/proc/self/fd').exists(), 'Linux descriptor check')
    def test_real_open_writer_is_rejected(self):
        entries, _ = inventory(self.left, self.right)
        with (self.right/'IM/train/x.npy').open('r+b'):
            with self.assertRaises(RuntimeError): reject_writers(entries)

    @unittest.skipUnless(Path('/proc/self/fd').exists(), 'Linux descriptor check')
    def test_read_only_file_passes_full_process_scan(self):
        entries, _ = inventory(self.left, self.right)
        with (self.right/'IM/train/x.npy').open('rb'):
            self.assertEqual(reject_writers(entries)['other_uninspectable_own_processes'], 0)


if __name__ == '__main__': unittest.main()
