import json
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from development.predict.common.plan6_core_comparison import analyze_final
from development.predict.common.plan6_core_final import final_task
from development.predict.common.plan6_metrics import mean_statistics
from development.predict.common.plan6_storage import PartitionWriter,json_new,verify_partition


class ScopedComparison(unittest.TestCase):
    def test_same_family_routes_stay_separate_and_holm_covers_all_eight_tests(self):
        tasks=[final_task({'symbol':s,'family':f,'mode':'T1','window':w},seed)
               for s in ('IM','ETF') for f,w in (('mlp','W0'),('mlp','W1'),('ridge','W0'))
               for seed in ((0,) if f=='ridge' else (0,1,2))]
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary);(run/'completed').mkdir()
            json_new(run/'context.json',{'code_hash':'fixture_only'})
            json_new(run/'selection.lock.json',{'test_fixture_only':True})
            for task in tasks:
                json_new(run/'completed'/f"{task['task_id']}.json",{'test_fixture_only':True})
                for split in ('historical_2025','historical_2026'):
                    days=[]
                    for i in range(6):
                        y=np.ones((i+1,6));valid=np.ones_like(y,dtype=bool)
                        offset=4 if task['family']=='ridge' else task['seed']+(.5 if task['window']=='W1' else 1.)
                        days.append({'day':f'2025-01-{i+1:02}','key_hash':str(i),'ready_count':i+1,'count':[i+1]*6,
                                     'zero':mean_statistics(y*0,y,valid),'mean':mean_statistics(y+offset,y,valid)})
                    identity={'task_id':task['task_id'],'split':split,'dates':[d['day'] for d in days],'evaluation_scale':[1]*6}
                    with PartitionWriter(run/'metrics'/task['task_id']/split,identity,free_floor=0) as writer:
                        json_new(writer.path/'days.json',days);writer.commit({'summary':{'fixture_only':True}})
            with ExitStack() as stack:
                for name,value in (('verify_static',lambda *a:None),('verify_environment',lambda *a:None),
                                   ('verify_code',lambda *a:'fixture_only'),('validate_completed',lambda *a:True)):
                    stack.enter_context(patch('development.predict.run_plan6.'+name,value))
                stack.enter_context(patch('development.predict.common.plan6_core_comparison.final_entries',return_value=[{'task':t} for t in tasks]))
                meta=analyze_final(run)
                self.assertEqual(meta['primary_tests'],8)
                self.assertEqual(meta['horizon_rows'],288)
                self.assertEqual(meta['score_rows'],48)
                folder=run/'metrics/core_final_comparison';verify_partition(folder)
                tests=json.loads((folder/meta['attempt']/'primary_tests_8.json').read_text())
                self.assertEqual(tests['holm']['family_size'],8)
                self.assertEqual(len({(t['configuration_id'],t['split']) for t in tests['tests']}),8)
                rows=json.loads((folder/meta['attempt']/'all_final_summaries.json').read_text())
                self.assertEqual(len(rows),28)
                self.assertEqual(analyze_final(run),meta)


if __name__=='__main__':unittest.main()
