import copy
import unittest
import json
from pathlib import Path
import tempfile

from development.predict.common.plan6_core_selection import core_registry, rank_core
from development.predict.common.plan6_registry import registrations


class CoreSelection(unittest.TestCase):
    def setUp(self):
        self.original=registrations()
        self.tasks=core_registry(self.original)
        self.rows=[{'task':t,'S':None if t['mode']=='T4' else 10.,'complexity':100} for t in self.tasks]

    def test_exact_scope_retains_differentiated_targets(self):
        from collections import Counter
        counts=Counter(t['family'] for t in self.tasks)
        self.assertEqual(counts['mlp'],48)
        self.assertEqual(counts['lightgbm'],36)
        self.assertEqual(counts['catboost'],24)
        self.assertEqual(counts['ridge'],6)
        self.assertEqual(sum(t['mode']=='T4' for t in self.tasks),12)
        self.assertTrue(all(t['pack']=='P2' and t['config']=='A' and t['seed']==0 for t in self.tasks))

    def test_three_fold_mean_not_best_fold_selects_and_seed_ids_are_original(self):
        for row in self.rows:
            t=row['task']
            if t['family']=='lightgbm' and t['mode']=='T1' and t['window']=='W0':
                row['S']={1:0.,2:0.,3:60.}[t['fold']]
            if t['family']=='mlp' and t['mode']=='T1' and t['window'] in ('W1','W3'):
                row['S']=1. if t['window']=='W1' else 2.
        result=rank_core(self.rows,self.original)
        self.assertEqual({(r['family'],r['window']) for r in result['selected']},{('mlp','W1'),('mlp','W3')})
        self.assertEqual(len(result['supplemental_registry']),24)
        self.assertEqual({t['seed'] for t in result['supplemental_registry']},{1,2})
        self.assertTrue(all(t in self.original for t in result['supplemental_registry']))

    def test_ridge_and_quantiles_do_not_take_mean_candidate_places(self):
        for row in self.rows:
            if row['task']['family']=='ridge':row['S']=-100.
            if row['task']['mode']=='T4':row['S']=-1000.
        result=rank_core(self.rows,self.original)
        self.assertTrue(all(r['family']!='ridge' and r['mode']!='T4' for r in result['selected']))
        self.assertEqual(len(result['quantile_routes']),4)
        self.assertEqual(len(result['ridge_references']),2)

    def test_missing_duplicate_nonfinite_and_changed_identity_are_rejected(self):
        cases=[self.rows[:-1],self.rows[:-1]+[self.rows[0]]]
        nonfinite=copy.deepcopy(self.rows);nonfinite[0]['S']=float('inf');cases.append(nonfinite)
        changed=copy.deepcopy(self.rows);changed[0]['task']['pack']='P0';cases.append(changed)
        for rows in cases:
            with self.subTest():
                with self.assertRaises(ValueError):rank_core(rows,self.original)

    def test_exact_ties_use_dispersion_then_complexity_then_lexical_order(self):
        for row in self.rows:
            t=row['task']
            if t['family']=='lightgbm' and t['mode']=='T1' and t['window']=='W0':
                row['S']={1:0.,2:10.,3:20.}[t['fold']]
            if t['family']=='mlp' and t['mode']=='T1' and t['window']=='W1':row['complexity']=1
        result=rank_core(self.rows,self.original)
        for symbol in ('IM','ETF'):
            rows=[r for r in result['ranking'] if r['symbol']==symbol]
            self.assertEqual((rows[0]['family'],rows[0]['mode'],rows[0]['window']),('mlp','T1','W1'))
            self.assertEqual((rows[1]['family'],rows[1]['mode']),('catboost','T0-I'))
            self.assertEqual((rows[-1]['family'],rows[-1]['mode'],rows[-1]['window']),('lightgbm','T1','W0'))

    def test_supplemental_scope_checks_selection_and_core_receipts(self):
        from development.predict.run_plan6 import scoped_development_tasks
        from development.predict.common.plan6_storage import digest,json_new
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary);scope=run/'supplemental';scope.mkdir()
            (run/'completed').mkdir()
            result=rank_core(self.rows,self.original)
            for task in self.tasks:json_new(run/'completed'/f"{task['task_id']}.json",{'test_only':True})
            result['completed_receipts']={t['task_id']:digest(run/'completed'/f"{t['task_id']}.json") for t in self.tasks}
            selection=run/'selection.json';json_new(selection,result)
            json_new(scope/'registry.json',result['supplemental_registry'])
            json_new(scope/'stage.json',{'scope':'supplemental24','selection_path':str(selection),
                                       'selection_sha256':digest(selection)})
            tasks,kind=scoped_development_tasks(run,scope,self.original)
            self.assertEqual((len(tasks),kind),(24,'supplemental24'))
            first=run/'completed'/f"{self.tasks[0]['task_id']}.json"
            saved=first.read_bytes();first.write_text('{}')
            with self.assertRaisesRegex(ValueError,'completion evidence'):scoped_development_tasks(run,scope,self.original)
            first.write_bytes(saved)
            altered=json.loads((scope/'registry.json').read_text());altered[0]['seed']=0
            (scope/'registry.json').write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError,'frozen core selection'):scoped_development_tasks(run,scope,self.original)


if __name__=='__main__':unittest.main()
