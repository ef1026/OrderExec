import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import retire_legacy_predictions as archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.out=self.root/'ledger';self.out.mkdir()
        self.folder=self.root/'predictions';self.folder.mkdir()
        self.protected=self.folder/'complete.json';self.protected.write_text('{"original":true}\n')
        self.kept=self.folder/'2025-01-02.parquet';self.kept.write_bytes(b'kept sample')
        self.target=self.folder/'2025-01-03.parquet';self.target.write_bytes(b'rebuildable sample')
        s=self.target.stat()
        self.entry={'path':str(self.target),'device':s.st_dev,'inode':s.st_ino,'bytes':s.st_size,
                    'sha256':archive.sha(self.target),'allocated_bytes':s.st_blocks*512,'links':s.st_nlink}
        self.intent={'protocol':archive.PROTOCOL,'source_sha256':archive.sha(archive.__file__),
            'entries':[self.entry],'protected_sha256':{str(p):archive.sha(p) for p in (self.protected,self.kept)},
            'folders':{str(self.folder):{'original_complete_sha256':archive.sha(self.protected),'kept_day':'2025-01-02'}}}
        archive.new_json(self.out/'intent.json',self.intent)
        archive.new_json(self.out/'authorization.json',{'protocol':archive.PROTOCOL,'intent_sha256':archive.sha(self.out/'intent.json')})

    def run_archive(self):
        with patch.object(archive,'reject_readers',return_value={'test':True}):return archive.retire(self.out)

    def test_retire_and_repeat_preserve_manifest_sample_and_journal(self):
        original=self.protected.read_bytes();result=self.run_archive()
        self.assertFalse(self.target.exists());self.assertTrue(self.kept.exists())
        self.assertEqual(self.protected.read_bytes(),original)
        self.assertEqual(result['retired_tables'],1);self.assertFalse(result['all_per_row_tables_available'])
        journals=list(self.out.glob('operations_*.jsonl'))
        self.assertEqual(self.run_archive(),result);self.assertEqual(list(self.out.glob('operations_*.jsonl')),journals)

    def test_unknown_missing_target_rejected(self):
        self.target.unlink()
        with self.assertRaisesRegex(ValueError,'without deletion intent'):self.run_archive()
        self.assertFalse((self.out/'complete.json').exists())

    def test_changed_target_rejected(self):
        self.target.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed or reappeared'):self.run_archive()
        self.assertTrue(self.target.exists())

    def test_symlink_target_rejected(self):
        self.target.unlink();self.target.symlink_to(self.kept)
        with self.assertRaisesRegex(ValueError,'changed or reappeared'):self.run_archive()
        self.assertTrue(self.kept.exists())

    def test_protected_change_rejected_before_delete(self):
        self.protected.write_text('changed')
        with self.assertRaisesRegex(ValueError,'Protected dependency changed'):self.run_archive()
        self.assertTrue(self.target.exists())

    def test_intent_change_rejected(self):
        self.intent['entries']=[];(self.out/'intent.json').write_text(json.dumps(self.intent))
        with self.assertRaisesRegex(ValueError,'intent changed'):self.run_archive()
        self.assertTrue(self.target.exists())

    def test_resume_after_unlink_keeps_uncertain_space_accounting_explicit(self):
        (self.out/'operations_1.jsonl').write_text(json.dumps({'event':'delete_intent','path':str(self.target)})+'\n')
        self.target.unlink();result=self.run_archive()
        self.assertEqual(result['unobserved_release_after_interruption'],1)
        self.assertEqual(result['observed_released_allocated_bytes'],0)

    def test_interrupted_unlink_preserves_intent_and_can_resume(self):
        original=Path.unlink
        def interrupt(path,*args,**kwargs):
            if path==self.target:raise OSError('simulated interruption')
            return original(path,*args,**kwargs)
        with patch.object(Path,'unlink',interrupt):
            with self.assertRaisesRegex(OSError,'simulated interruption'):self.run_archive()
        self.assertTrue(self.target.exists());self.assertTrue(list(self.out.glob('failure_*.json')))
        self.assertEqual(self.run_archive()['retired_tables'],1)

    @unittest.skipUnless(Path('/proc').is_dir(),'Linux descriptor check')
    def test_open_reader_is_detected(self):
        with self.target.open('rb'):
            with self.assertRaisesRegex(RuntimeError,'currently open'):archive.reject_readers([self.entry])


if __name__=='__main__':unittest.main()
