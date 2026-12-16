"""Check the prespecified acceptance conditions independently of model training."""
import unittest

from development.report.export_plan6_acceptance import evaluate_family


class AcceptanceTests(unittest.TestCase):
    def fixture(self):
        periods, tests = {}, {}
        for split in ('historical_2025', 'historical_2026'):
            periods[split] = {'symbol':'IM','family':'synthetic','split':split,
                'seed_metrics':{'mse':{'mean':[.9]*6}},
                'per_seed_metrics':[{'S':.9,'mse':[.9]*6} for _ in range(3)],
                'baselines':{'P2_ridge':{'metrics':{'S':1.,'mse':[1.]*6},
                    'family_daily':{'intervals':{'delta_S':{'observed':-.1}}},
                    'family_block_5':{'intervals':{'delta_S':{'observed':-.1,'lower':-.2,'upper':.02}}}},
                    'zero':{'family_daily':{'intervals':{'delta_S':{'observed':.4}}}}}}
            tests[split] = {'symbol':'IM','family':'synthetic','split':split,'p_holm':.01,'reject_005':True}
        route = [{'fold':i,'model_S':.9 if i<3 else 1.1,'ridge_S':1.} for i in (1,2,3)]
        return periods,tests,route

    def test_ridge_improvement_is_not_claimed_against_zero_or_as_upgrade(self):
        p,t,r = self.fixture()
        result = evaluate_family('IM','synthetic',p,t,r)
        self.assertTrue(result['historical_improvement_candidate'])
        self.assertTrue(result['key_horizon_guard_both_periods'])
        self.assertEqual(result['development_improving_folds'],2)
        self.assertFalse(result['beats_zero_S_both_periods'])
        self.assertFalse(result['predictive_upgrade_declared'])
        self.assertEqual(result['historical_periods']['historical_2025']['block_5_delta_S_interval']['upper'],.02)

    def test_each_historical_rule_must_hold(self):
        for failure in ('holm','second_period','development_folds'):
            with self.subTest(failure=failure):
                p,t,r = self.fixture()
                if failure=='holm':t['historical_2026']['reject_005']=False
                elif failure=='second_period':p['historical_2026']['baselines']['P2_ridge']['family_daily']['intervals']['delta_S']['observed']=.01
                else:r[1]['model_S']=1.01
                self.assertFalse(evaluate_family('IM','synthetic',p,t,r)['historical_improvement_candidate'])

    def test_key_horizon_boundary_and_seed_variation_are_separate(self):
        p,t,r = self.fixture()
        p['historical_2026']['seed_metrics']['mse']['mean'][1]=1.01
        p['historical_2026']['per_seed_metrics'][0]={'S':1.1,'mse':[1.1]*6}
        result=evaluate_family('IM','synthetic',p,t,r)
        self.assertTrue(result['key_horizon_guard_both_periods'])
        self.assertFalse(result['all_seeds_improve_S_both_periods'])
        p['historical_2026']['seed_metrics']['mse']['mean'][1]=1.010001
        self.assertFalse(evaluate_family('IM','synthetic',p,t,r)['key_horizon_guard_both_periods'])
        p['historical_2026']['seed_metrics']['mse']['mean'][1]=None
        self.assertFalse(evaluate_family('IM','synthetic',p,t,r)['key_horizon_guard_both_periods'])

    def test_missing_period_or_fold_is_rejected(self):
        p,t,r=self.fixture()
        with self.assertRaisesRegex(ValueError,'Both registered'):
            evaluate_family('IM','synthetic',{'historical_2025':p['historical_2025']},t,r)
        with self.assertRaisesRegex(ValueError,'All three'):
            evaluate_family('IM','synthetic',p,t,r[:2])


if __name__=='__main__':
    unittest.main()
