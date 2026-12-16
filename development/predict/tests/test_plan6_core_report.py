import copy
import json
from pathlib import Path
import tempfile
import unittest

from development.predict.common.plan6_registry import registrations
from development.predict.common.plan6_core_selection import core_registry,rank_core
from development.predict.common.plan6_storage import digest,json_new
from development.report.export_plan6_core_results import study_registry,neural_design
from development.report.render_plan6_core_report import report_text,verify_export,probability_panel


class CoreReport(unittest.TestCase):
    def selection(self):
        original=registrations();core=core_registry(original)
        rows=[{'task':t,'S':None if t['mode']=='T4' else 10.,'complexity':100} for t in core]
        return original,core,rank_core(rows,original)

    def test_supplemental_tasks_are_not_left_in_the_excluded_count(self):
        original,core,selection=self.selection();tasks=study_registry(original,core,selection)
        self.assertEqual((len(tasks),len(original)-len(tasks)),(186,4113))
        selection=copy.deepcopy(selection)
        selection['supplemental_registry'][0]['pack']='P0'
        with self.assertRaises(ValueError):study_registry(original,core,selection)

    def test_export_gate_rejects_missing_groups_and_modified_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);json_new(p/'data.json',{'test_only':True})
            receipt={'passed':True,'core_groups':162,'supplemental_groups':24,'final_groups':14,
                'all_completed_receipts':{str(i):'fixture_only' for i in range(200)},'not_requested_original_groups':4113,
                'files':{'data.json':{'sha256':digest(p/'data.json'),'bytes':(p/'data.json').stat().st_size}}}
            json_new(p/'complete.json',receipt);self.assertEqual(verify_export(p),receipt)
            (p/'data.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Export file'):verify_export(p)
            receipt['supplemental_groups']=0;(p/'complete.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,'Incomplete'):verify_export(p)

    def test_report_preserves_all_routes_negative_results_and_undefined_intervals(self):
        _,_,selection=self.selection();results=[];tests=[];acceptance=[]
        for route in selection['selected']:
            name='/'.join(route[k] for k in ('symbol','family','mode','window'))
            acceptance.append({**route,'configuration_id':name,'development_improving_folds':1,
                'historical_improvement_candidate':False,'key_horizon_guard_both_periods':False,
                'beats_zero_S_both_periods':False,'all_seeds_improve_S_both_periods':False})
            for split in ('historical_2025','historical_2026'):
                results.append({**route,'configuration_id':name,'split':split,
                    'seed_metrics':{'S':{'mean':2.,'sample_std':.1}},'baselines':{b:{'metrics':{'S':1.},
                        'family_daily':{'intervals':{'delta_S':{'observed':1.,'lower':.5,'upper':2.},
                            'S_improvement_percent':{'observed':-100.,'lower':None,'upper':None}}}} for b in ('P2_ridge','zero')}})
                tests.append({**route,'configuration_id':name,'split':split,'reject_005':False,'improvement_S':-1.,'p_holm':None})
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);json_new(folder/'primary_tests_8.json',{'tests':tests})
            text=report_text(Path('synthetic_fixture'),folder,results,selection,acceptance,[],folder/'report.md')
        self.assertEqual(text.count('-100 [未定义, 未定义]'),16)
        self.assertIn('0 项通过预先登记的 Holm',text)
        self.assertIn('4,113 个不在本轮',text)
        self.assertIn('Dropout',text);self.assertIn('权重衰减分组',text)
        for row in selection['ranking']:
            self.assertIn('| '+row['symbol']+' | '+ '/'.join(row[k] for k in ('family','mode','window'))+' |',text)

    def test_probability_plot_keeps_six_horizons_and_undefined_bins(self):
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        row={'task':{'family':'mlp','mode':'T3','window':'W0','seed':0,'symbol':'IM'},'summary':{'probability':[
            {'reliability_bins':[{'predicted_frequency':[None,.2,.8],'actual_frequency':[None,.3,.7]}]*3}]*6}}
        original=copy.deepcopy(row);fig=probability_panel(row)
        self.assertEqual(len(fig.axes),6)
        self.assertEqual([a.get_title() for a in fig.axes],['1 seconds','2 seconds','4 seconds','8 seconds','16 seconds','32 seconds'])
        self.assertEqual(row,original);plt.close(fig)

    def test_effective_weight_decay_overrides_defaults_and_dropout_zero_is_explicit(self):
        from development.predict.common.plan6_neural import build,optimizer
        task=next(t for t in registrations() if t['family']=='mlp' and t['config']=='A' and t['symbol']=='ETF' and t['pack']=='P2' and t['mode']=='T1')
        model=build('mlp',124,28,1,'A');opt,names=optimizer(model,'A')
        history={'architecture':repr(model),'decay_groups':names,'parameter_count':sum(p.numel() for p in model.parameters())}
        design=neural_design(task,{'horizon_index':0},history)
        self.assertEqual(opt.defaults['weight_decay'],.01)
        self.assertEqual([g['weight_decay'] for g in design['effective_optimizer_parameter_groups']],[1e-4,0.])
        self.assertEqual(json.loads(json.dumps(design)),design)
        self.assertTrue(design['no_dropout_present']);self.assertEqual(design['dropout_settings'],{})
        self.assertFalse(design['new_training_or_inference'])
        history['architecture']='changed'
        with self.assertRaisesRegex(ValueError,'architecture'):neural_design(task,{'horizon_index':0},history)


if __name__=='__main__':unittest.main()
