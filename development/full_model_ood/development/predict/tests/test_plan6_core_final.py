import unittest
import json
from pathlib import Path
import tempfile
import sys
from types import ModuleType,SimpleNamespace
from contextlib import ExitStack
from unittest.mock import patch

from development.predict.common.plan6_core_final import selected_round_mapping,final_task,final_entries
from development.predict.common.plan6_registry import registrations
from development.predict.common.plan6_selection import final_round_mapping


class CoreFinal(unittest.TestCase):
    def setUp(self):self.tasks=registrations()

    def route(self,family,window='W0'):
        return {'symbol':'IM','family':family,'mode':'T1','window':window}

    def records(self,family):
        result={}
        for task in self.tasks:
            if task['family']!=family:continue
            selection=({'epochs':task['fold']+3*task['seed']+(20 if task['window']=='W1' else 0)}
                       if family=='mlp' else {'rounds':10*task['fold']+task['seed']})
            result[task['task_id']]={'members':{'joint':{'selection':{'mean':selection}}}}
        return result

    def test_w0_is_equivalent_to_original_branch_mapping(self):
        for family in ('mlp','lightgbm','extra_trees','random_forest'):
            records=self.records(family)
            actual=selected_round_mapping(self.tasks,records,self.route(family))
            original=final_round_mapping(self.tasks,records,family,'IM','A','T1')
            self.assertEqual(actual['selected'],original['selected'])
            self.assertEqual(actual['source_task_ids'],original['source_task_ids'])

    def test_selected_window_is_not_replaced_by_w0(self):
        records=self.records('mlp')
        actual=selected_round_mapping(self.tasks,records,self.route('mlp','W1'))
        self.assertEqual(actual['selected']['joint']['mean']['epochs'],25)
        self.assertTrue(all(t['window']=='W1' for t in self.tasks if t['task_id'] in actual['source_task_ids']))
        self.assertEqual(len(actual['source_task_ids']),9)

    def test_missing_seed_and_branch_are_rejected(self):
        records=self.records('mlp');route=self.route('mlp')
        ids=selected_round_mapping(self.tasks,records,route)['source_task_ids']
        with self.assertRaisesRegex(ValueError,'coverage'):
            selected_round_mapping([t for t in self.tasks if t['task_id']!=ids[0]],records,route)
        records[ids[0]]['members']['joint']['selection']['extra']={'epochs':1}
        with self.assertRaisesRegex(ValueError,'branch'):selected_round_mapping(self.tasks,records,route)

    def test_distinct_routes_same_family_have_distinct_final_identities(self):
        rows=[final_task(self.route('mlp',window),seed) for window in ('W0','W1') for seed in (0,1,2)]
        self.assertEqual(len({t['task_id'] for t in rows}),6)
        self.assertTrue(all(t['fold']=='final' and t['purpose']=='mean' for t in rows))
        self.assertEqual(final_task(self.route('ridge'),0)['purpose'],'reference')

    def test_final_lock_requires_four_routes_three_seeds_and_both_references(self):
        from development.predict.common.plan6_storage import digest,json_new
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary);(run/'audit/final_combo_probe_01').mkdir(parents=True)
            routes=[dict(self.route('mlp',window),symbol=symbol) for symbol in ('IM','ETF') for window in ('W0','W1')]
            references=[dict(self.route('ridge'),symbol=symbol) for symbol in ('IM','ETF')]
            json_new(run/'core_selection.json',{'selected':routes,'ridge_references':references})
            entries=[{'task':final_task(route,seed)} for route in routes+references
                     for seed in ((0,) if route['family']=='ridge' else (0,1,2))]
            draft={'scope':'core162','development_groups':186,'core_development_groups':162,'supplemental_groups':24,
                   'metric_manifests':{str(i):'test_only' for i in range(186)},'final_periods_used_for_selection':False,
                   'selection_repeated_after_seed_review':False,'core_selection_path':str(run/'core_selection.json'),
                   'core_selection_sha256':digest(run/'core_selection.json'),'final_groups':entries}
            json_new(run/'selection.json',draft)
            probe=run/'audit/final_combo_probe_01/complete.json'
            json_new(probe,{'passed':True,'failures':[],'results':[{'task_id':e['task']['task_id']} for e in entries]})
            lock={**draft,'interface_probe_sha256':digest(probe)};path=run/'selection.lock.json';json_new(path,lock)
            self.assertEqual(len(final_entries(run)),14)
            lock['final_groups']=entries[:-1];path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError,'Final registry'):final_entries(run)
            lock['final_groups']=entries;lock['final_periods_used_for_selection']=True;path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError,'selection lock'):final_entries(run)

    def test_scheduler_dispatches_scoped_workers_and_reports_fourteen(self):
        from development.predict.run_plan6 import schedule,GIB
        from development.predict.common.plan6_storage import digest,json_new
        tasks=[final_task(dict(self.route(f,w),symbol=s),seed) for s in ('IM','ETF')
               for f,w in (('mlp','W0'),('mlp','W1'),('ridge','W0')) for seed in ((0,) if f=='ridge' else (0,1,2))]
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary).resolve();scope=run/'scope'
            for name in ('scope/source','scheduling','completed','logs','models','metrics','predictions','source','audit'):
                (run/name).mkdir(parents=True,exist_ok=True)
            json_new(run/'context.json',{'code_hash':'fixture'})
            json_new(run/'registry.json',self.tasks);json_new(scope/'registry.json',tasks)
            json_new(run/'selection.lock.json',{'fixture_only':True});json_new(run/'audit/final_ready.json',{'fixture_only':True})
            json_new(scope/'stage.json',{'scope':'final14','selection_lock_sha256':digest(run/'selection.lock.json')})
            json_new(scope/'evidence.json',{'passed':True,'fixture_only':True})
            json_new(scope/'runtime.json',{'original_registry_sha256':digest(run/'registry.json'),
                'core_registry_sha256':digest(scope/'registry.json'),'gpu_slots_per_device':4,'ram_budget_bytes':224*GIB,
                'admission_overrides':{'cpu_workers':16,'final_preparation_reservation_bytes':0,
                    'task_ram_reservation_bytes':{'table':6*GIB,'sequence_or_flat':20*GIB},
                    'task_write_reservation_bytes':{'forest':4*GIB,'other':2*GIB}},
                'evidence':[{'path':str(scope/'evidence.json'),'sha256':digest(scope/'evidence.json')}]})
            json_new(run/'scheduling/admission.json',{'cpu_workers':4,'gpu_index':6,'gpu_indices':[6,2],
                'gpu_reservation_bytes':GIB,'archive_root':str(run),'archive_free_floor_bytes':10*GIB})
            launched=[]
            def launch(command,**kwargs):
                self.assertIn(str(scope/'source/run_plan6_final_scope.py'),command)
                self.assertIn('--scope',command);key=command[-1];launched.append(key)
                json_new(run/'completed'/f'{key}.json',{'fixture_only':True})
                return SimpleNamespace(poll=lambda:0,terminate=lambda:None,wait=lambda:0)
            module=ModuleType('development.predict.common.plan6_final');module.final_entries=lambda r:[{'task':t} for t in tasks]
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules,{module.__name__:module}))
                for name,value in (('verify_static',lambda p:None),('verify_environment',lambda p:None),('verify_code',lambda p:'fixture'),
                        ('validate_completed',lambda *a:False),('host_memory',lambda:(700*GIB,500*GIB)),
                        ('gpu_available',lambda *a:True),('resource_observations',lambda a:{})):
                    stack.enter_context(patch('development.predict.run_plan6.'+name,value))
                for name,value in (('os.cpu_count',256),('os.sched_getaffinity',set(range(96))),('os.getloadavg',(0,0,0)),
                                   ('shutil.which','/usr/bin/taskset'),('shutil.disk_usage',SimpleNamespace(free=100*GIB)),('time.sleep',None)):
                    stack.enter_context(patch('development.predict.run_plan6.'+name,return_value=value,create=True))
                stack.enter_context(patch('development.predict.run_plan6.subprocess.Popen',side_effect=launch))
                schedule(run,phase='final',core_scope=scope)
            receipt=json.loads(next((run/'scheduling').glob('finished_*.json')).read_text())
            self.assertEqual(len(set(launched)),14)
            self.assertEqual((receipt['scope'],receipt['completed'],receipt['expected'],receipt['passed']),('final14',14,14,True))


if __name__=='__main__':unittest.main()
