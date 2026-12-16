"""The report must retain poor and undefined results without upgrading claims."""
import unittest

from development.report.render_report6 import report_text, table
from development.predict.common.plan6_registry import FAMILIES


class ReportTextTests(unittest.TestCase):
    def test_all_families_negative_results_and_undefined_values_remain(self):
        contexts, tests = {}, []
        for symbol in ('IM', 'ETF'):
            for split in ('historical_2025', 'historical_2026'):
                results = []
                for family in FAMILIES:
                    results.append({'family': family, 'seed_metrics': {'S': {'mean': 2., 'sample_std': .1}},
                        'baselines': {name: {'metrics': {'S': 1.}, 'family_daily': {'intervals': {
                            'delta_S': {'observed': 1., 'lower': .5, 'upper': 2.},
                            'S_improvement_percent': {'observed': -100., 'lower': None, 'upper': None}}}}
                            for name in ('P2_ridge', 'zero')}})
                    tests.append({'symbol': symbol, 'split': split, 'family': family,
                                  'reject_005': False, 'improvement_S': -1., 'p_holm': None})
                contexts[(symbol, split)] = results
        selection = {'selection': {f'{s}/{f}': {k: {'chosen': v} for k,v in
            [('config', 'A'), ('pack', 'P2'), ('mode', 'T1'), ('window', 'W0')]}
            for s in ('IM', 'ETF') for f in FAMILIES}}
        keys = ('horizons', 'scores', 'plan', 'selection', 'final_models', 'coverage', 'monthly',
                'paired_daily', 'ancillary', 'tests', 'figures', 'legacy', 'latency',
                'development', 'development_fits', 'resources', 'acceptance')
        acceptance = [{'symbol':s,'family':f,'historical_improvement_candidate':False,
                       'development_improving_folds':1,'key_horizon_guard_both_periods':False,
                       'beats_zero_S_both_periods':False,'all_seeds_improve_S_both_periods':False,
                       'final_combination_directly_registered_in_all_development_folds':False}
                      for s in ('IM','ETF') for f in FAMILIES]
        text = report_text('synthetic_fixture', contexts, tests, selection,
            {'logical_queue_references': 4893, 'actual_completed_fits_by_stage': {'inner_fit': 1}},
            {'actual_completed_fits_by_purpose': {'mean': 1}}, {k: f'{k}.json' for k in keys}, [], acceptance)
        self.assertIn('0 项综合误差 S 的点估计下降，0 项通过', text)
        self.assertEqual(text.count('-100 [未定义, 未定义]'), 88)
        for family in FAMILIES:
            self.assertEqual(text.count(f'| {family} | P2_ridge |'), 4)
            self.assertEqual(text.count(f'| {family} | zero |'), 4)
        self.assertIn('不能称为全新前向测试', text)
        self.assertIn('不能保证未来不发生过拟合', text)
        self.assertIn('未提交的中断尝试单列', text)
        self.assertIn('不能据此宣称模型升级成功', text)
        self.assertIn('路线改善折数',text)
        self.assertEqual(text.count('| 否 | 1/3 | 否 | 否 | 否 | 否 |'),22)

    def test_table_escapes_embedded_markdown(self):
        self.assertIn('a\\|b<br>c', table(['value'], [['a|b\nc']]))


if __name__ == '__main__':
    unittest.main()
