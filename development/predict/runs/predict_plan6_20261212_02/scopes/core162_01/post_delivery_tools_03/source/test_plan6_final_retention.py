import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import plan6_final_retention as r


def strict(folder,identity=None):
    meta=r.read(folder/'complete.json')
    if identity is not None and identity!=meta['identity']:raise ValueError('identity')
    for name,item in meta['files'].items():r.checked_file(folder/meta['attempt']/name,item)
    return meta


class FinalRetentionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.run=Path(self.tmp.name).resolve();self.ledger=self.run/'retention';self.ledger.mkdir()
        self.model=self.run/'models/candidate/final_fit/h0';self.attempt=self.model/'attempt_1';self.attempt.mkdir(parents=True)
        data={'model.pt':b'weight','parameters_history.json':b'{"epochs":3}','preprocessing.json':b'{"columns":["a"]}'}
        for name,value in data.items():(self.attempt/name).write_bytes(value)
        self.meta={'attempt':self.attempt.name,'identity':{'member':'h0'},'reload_exact':True,
            'files':{name:{'bytes':len(value),'sha256':r.sha(self.attempt/name)} for name,value in data.items()}}
        r.new_json(self.model/'complete.json',self.meta)
        self.proof=self.run/'delivery.json';r.new_json(self.proof,{'passed':True})
        self.record={'protocol':r.PROTOCOL,'source_sha256':r.sha(r.__file__),
            'protected_sha256':{str(self.proof):r.sha(self.proof)},'tasks':[{'task_id':'candidate','fold':'final'}],
            'members':{'candidate/final_fit/h0':{'attempt':self.attempt.name,'manifest_sha256':r.sha(self.model/'complete.json'),
                'removed':{'model.pt':self.meta['files']['model.pt']}}}}
        r.new_json(self.ledger/'authorization.json',{'record':self.record,'record_sha256':r.fingerprint(self.record)})
        self.active=patch.object(r,'task_is_active',return_value=False);self.active.start();self.addCleanup(self.active.stop)
        self.readers=patch.object(r,'reject_readers',return_value={});self.readers.start();self.addCleanup(self.readers.stop)

    def retire(self):return r.retire(self.run,self.ledger,r.validate_record(self.ledger),strict)

    def test_release_and_repeat_preserve_original_evidence_but_not_loadability(self):
        before=r.sha(self.model/'complete.json');result=self.retire()
        with self.assertRaises(FileNotFoundError):strict(self.model)
        self.assertEqual(r.final_partition(self.run,self.model,strict,self.record),self.meta)
        self.assertEqual(result,self.retire());self.assertEqual(before,r.sha(self.model/'complete.json'))
        self.assertTrue((self.attempt/'preprocessing.json').exists());self.assertFalse(result['checkpoint_loadable'])

    def test_unregistered_missing_weight_still_fails(self):
        (self.attempt/'model.pt').unlink()
        with self.assertRaises(FileNotFoundError):r.final_partition(self.run,self.model,strict,{'members':{}})

    def test_kept_metadata_change_rejected(self):
        self.retire();(self.attempt/'preprocessing.json').write_text('{}')
        with self.assertRaises(ValueError):r.final_partition(self.run,self.model,strict,self.record)

    def test_manifest_change_rejected(self):
        (self.model/'complete.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'manifest changed'):self.retire()
        self.assertTrue((self.attempt/'model.pt').exists())

    def test_delivery_evidence_change_rejected_before_deletion(self):
        self.proof.write_text('{}')
        with self.assertRaisesRegex(ValueError,'delivery dependency changed'):self.retire()
        self.assertTrue((self.attempt/'model.pt').exists())

    def test_active_worker_rejected(self):
        with patch.object(r,'task_is_active',return_value=True):
            with self.assertRaisesRegex(RuntimeError,'worker became active'):self.retire()
        self.assertTrue((self.attempt/'model.pt').exists())

    def test_open_reader_rejected(self):
        with patch.object(r,'reject_readers',side_effect=RuntimeError('reader active')):
            with self.assertRaisesRegex(RuntimeError,'reader active'):self.retire()
        self.assertTrue((self.attempt/'model.pt').exists())

    def test_interrupted_deletion_can_resume(self):
        original=Path.unlink
        def stop(path,*args,**kwargs):
            if path==self.attempt/'model.pt':raise OSError('interrupted')
            return original(path,*args,**kwargs)
        with patch.object(Path,'unlink',stop):
            with self.assertRaises(OSError):self.retire()
        self.assertTrue(list(self.ledger.glob('delete_intent_*.json')))
        self.assertEqual(self.retire()['released_logical_bytes'],6)

    def test_missing_local_delivery_stops_authorization(self):
        with self.assertRaises(FileNotFoundError):r.delivery_dependencies(self.run,self.run/'scope',self.run/'missing.json')
        self.assertTrue((self.attempt/'model.pt').exists())


if __name__=='__main__':unittest.main()
