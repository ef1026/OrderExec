"""Retention must preserve evidence without certifying a loadable model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from development.maintenance import plan6_retention as r


def strict(folder, identity=None):
    folder = Path(folder)
    meta = r.read(folder/'complete.json')
    if identity is not None and meta['identity'] != identity:
        raise ValueError('identity')
    for name, spec in meta['files'].items():
        r.checked_file(folder/meta['attempt']/name, spec)
    return meta


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name).resolve()
        self.task = {'task_id': 'candidate', 'fold': 'fold1'}
        (self.run/'completed').mkdir()
        (self.run/'retention').mkdir()
        r.new_json(self.run/'completed/candidate.json', {'task': self.task})
        r.new_json(self.run/'context.json', {'code_hash': 'frozen'})
        r.new_json(self.run/'retention/policy.json', {
            'protocol': r.PROTOCOL, 'allowed_weight_names': sorted(r.WEIGHTS),
            'allowed_stages': ['inner_fit', 'outer_refit'], 'source_sha256': {}})
        self.members = []
        for stage in ('inner_fit', 'outer_refit'):
            group = self.run/'models/candidate'/stage
            member = group/'h0'
            self.partition(member, {'model.pt': b'checkpoint', 'preprocessing.json': b'{}',
                                   'reload_probe.npz': b'probe'}, reload_exact=True)
            self.partition(group, {'members.json': json.dumps({'members': {'h0': {}}}).encode()})
            self.members.append(member)
        self.original = {p: r.sha(p) for p in self.run.rglob('complete.json')}
        self.active = patch.object(r, 'task_is_active', return_value=False)
        self.active.start()
        self.addCleanup(self.active.stop)

    def partition(self, folder, files, **extra):
        attempt = folder/'attempt_0001'
        attempt.mkdir(parents=True)
        for name, data in files.items():
            (attempt/name).write_bytes(data)
        r.new_json(folder/'complete.json', {
            'identity': {'member': str(folder)}, 'attempt': attempt.name,
            'files': {n: {'bytes': len(v), 'sha256': r.sha(attempt/n)} for n,v in files.items()}, **extra})

    def validate(self, run, context, task):
        for member in self.members:
            strict(member)
        return True

    def retire(self):
        return r.retire_development_task(self.run, self.task, self.validate, strict)

    def test_release_keeps_manifests_evidence_and_rejects_strict_loading(self):
        self.assertEqual(self.retire()['released_logical_bytes'], 20)
        for member in self.members:
            with self.assertRaises(FileNotFoundError):
                strict(member)
            meta = r.evaluated_partition(self.run, member, strict)
            self.assertTrue(meta['reload_exact'])
            self.assertTrue((member/'attempt_0001/preprocessing.json').exists())
        self.assertEqual(self.original, {p: r.sha(p) for p in self.original})
        self.assertEqual(self.retire()['status'], 'weights_released')

    def test_missing_unauthorized_weight_rejected(self):
        (self.members[0]/'attempt_0001/model.pt').unlink()
        with self.assertRaises(FileNotFoundError):
            r.evaluated_partition(self.run, self.members[0], strict)
        with self.assertRaises(FileNotFoundError):
            self.retire()

    def test_retained_file_and_manifest_tampering_rejected(self):
        self.retire()
        member = self.members[0]
        (member/'attempt_0001/preprocessing.json').write_text('wrong')
        with self.assertRaises(ValueError):
            r.evaluated_partition(self.run, member, strict)
        (member/'attempt_0001/preprocessing.json').write_text('{}')
        (member/'complete.json').write_text('{}')
        with self.assertRaises(ValueError):
            r.evaluated_partition(self.run, member, strict)

    def test_receipt_authorization_and_policy_changes_rejected(self):
        self.retire()
        for path in (self.run/'completed/candidate.json',
                     self.run/'retention/tasks/candidate/authorization.json',
                     self.run/'retention/policy.json'):
            original = path.read_text()
            value = json.loads(original)
            value['changed'] = True
            if path.name == 'authorization.json':
                value['record']['strict_validation_passed'] = False
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                r.evaluated_partition(self.run, self.members[0], strict)
            path.write_text(original)

    def test_active_and_incomplete_tasks_deferred(self):
        with patch.object(r, 'task_is_active', return_value=True):
            self.assertEqual(self.retire()['status'], 'active_worker_deferred')
        (self.run/'completed/candidate.json').unlink()
        self.assertEqual(self.retire()['status'], 'incomplete_deferred')
        for member in self.members:
            strict(member)

    def test_final_task_and_member_writer_protected(self):
        with self.assertRaises(ValueError):
            r.retire_development_task(self.run, {**self.task, 'fold': 'final'}, self.validate, strict)
        (self.members[0]/'writer.json').write_text('{}')
        with self.assertRaises(ValueError):
            self.retire()
        for member in self.members:
            strict(member)

    def test_partial_deletion_resumes_and_preserves_failure_evidence(self):
        original_unlink = Path.unlink
        second_weight = self.members[1]/'attempt_0001/model.pt'
        def interrupt(path, *args, **kwargs):
            if path == second_weight:
                raise OSError('injected interruption')
            return original_unlink(path, *args, **kwargs)
        with patch.object(Path, 'unlink', interrupt):
            with self.assertRaises(OSError):
                self.retire()
        folder = self.run/'retention/tasks/candidate'
        auth_hash = r.sha(folder/'authorization.json')
        self.assertEqual(len(list(folder.glob('failure_*.json'))), 1)
        self.assertFalse((self.members[0]/'attempt_0001/model.pt').exists())
        self.assertTrue(second_weight.exists())
        for member in self.members:
            r.evaluated_partition(self.run, member, strict)
        self.retire()
        self.assertEqual(auth_hash, r.sha(folder/'authorization.json'))
        self.assertFalse(second_weight.exists())
        self.assertTrue((folder/'complete.json').exists())

    def test_atomic_json_does_not_overwrite_and_has_no_temporary_leftovers(self):
        path = self.run/'atomic.json'
        r.new_json(path, {'first': True})
        with self.assertRaises(FileExistsError):
            r.new_json(path, {'second': True})
        self.assertEqual(r.read(path), {'first': True})
        self.assertFalse(list(self.run.glob('.*.tmp')))

    def test_retirement_completion_tampering_rejected(self):
        self.retire()
        path = self.run/'retention/tasks/candidate/complete.json'
        value = r.read(path)
        value['checkpoint_loadable'] = True
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            r.evaluated_partition(self.run, self.members[0], strict)


if __name__ == '__main__':
    unittest.main()
