"""Tampering and coverage checks for the final server artifact audit."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from development.report.audit_report6 import verify_csv,verify_sources
from development.report.export_plan6_figures import verified_latency


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


class ReportAuditTests(unittest.TestCase):
    def test_latency_child_artifact_is_rechecked_not_just_parent_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);task={'task_id':'synthetic','family':'synthetic'}
            save(run/'selection.lock.json',{'synthetic':True})
            model=run/'models/synthetic/final_fit/complete.json'
            save(model,{'synthetic':True})
            folder=run/'audit/latency/synthetic'
            timing=folder/'attempt_0001/timings.json'
            value={'task':task,'all_repeat_predictions_exact':True,
                   'measurements':[{'batch_size':1},{'batch_size':128}]}
            save(timing,value)
            save(folder/'complete.json',{'attempt':'attempt_0001',
                 'identity':{'task_id':'synthetic','model_manifest_sha256':sha(model),'device':'cpu'},
                 'files':{'timings.json':{'bytes':timing.stat().st_size,'sha256':sha(timing)}}})
            save(run/'audit/latency_complete.json',{'passed':True,
                 'selection_lock_sha256':sha(run/'selection.lock.json'),
                 'models':{'synthetic':sha(folder/'complete.json')}})
            rows,_=verified_latency(run,[{'task':task}])
            self.assertEqual(len(rows),1)
            save(timing,{**value,'measurements':[{'batch_size':512}]})
            with self.assertRaisesRegex(ValueError,'partition integrity failure'):
                verified_latency(run,[{'task':task}])

    def test_csv_requires_all_original_rows_and_undefined_cells(self):
        source=[{'task':'one','mse':1.25,'ci':None},{'task':'two','mse':2.,'ci':-.1}]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'table.csv'
            def write(rows):
                with path.open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(source[0]))
                    writer.writeheader();writer.writerows(rows)
            write(source);self.assertEqual(verify_csv(path,source),2)
            write(source[:1])
            with self.assertRaisesRegex(ValueError,'row coverage'):
                verify_csv(path,source)
            write([{**source[0],'ci':0},source[1]])
            with self.assertRaisesRegex(ValueError,'values'):
                verify_csv(path,source)

    def test_all_historical_models_and_raw_bytes_are_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'formal';raw=root/'data/IM/day.parquet'
            raw.parent.mkdir(parents=True);raw.write_bytes(b'synthetic raw bytes; never parsed as data')
            shared=root/'development/predict/runs/shared/decoupled_20261205_03'
            save(shared/'data_manifest.json',{'files':[{'path':str(raw.relative_to(root)),
                                                      'bytes':raw.stat().st_size,'sha256':sha(raw)}]})
            save(run/'data_manifest.json',{'source_manifest_sha256':sha(shared/'data_manifest.json'),'files':1})
            models=[]
            for i in range(96):
                folder=root/'old'/str(i);folder.mkdir(parents=True)
                (folder/'weights.bin').write_bytes(b'synthetic weights')
                save(folder/'complete.json',{'files_sha256':{'weights.bin':sha(folder/'weights.bin')}})
                save(folder/'calibration_edges.json',{'synthetic':True})
                models.append({'path':str(folder.relative_to(root)),'complete_sha256':sha(folder/'complete.json'),
                               'calibration_edges_sha256':sha(folder/'calibration_edges.json')})
            save(shared/'models_frozen.json',{'models':models})
            save(run/'references/inventory.json',{'source_manifest_sha256':sha(shared/'models_frozen.json')})
            save(run/'context.json',{'root':str(root)})
            result=verify_sources(run)
            self.assertEqual(result['historical_models_verified'],96)
            self.assertEqual(result['historical_artifacts_verified'],96)
            (root/'old/95/weights.bin').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'Historical model artifact changed'):
                verify_sources(run)
            (root/'old/95/weights.bin').write_bytes(b'synthetic weights')
            raw.write_bytes(b'changed raw bytes')
            with self.assertRaisesRegex(ValueError,'Raw source changed'):
                verify_sources(run)


if __name__=='__main__':
    unittest.main()
