"""Plan9 calendar, crossed regimes and isolation invariants."""
from collections import Counter
from unittest import TestCase
from development.execution.experiments.plan9.registry import (
    FOLDS, SOURCES, WINDOWS, SYMBOLS, calendar, registry)


class RegistryTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = registry('fixed')

    def test_calendar(self):
        c = calendar()
        for sym in SYMBOLS:
            fitted = c['dates']['execution_fit'][sym]
            for f in FOLDS:
                row = c['folds'][sym][f]
                self.assertLess(row['train'][-1],row['valid'][0])
                self.assertLess(row['valid'][-1],row['information_before'])
                self.assertLessEqual(row['information_before'],row['output'][0])
            self.assertEqual(c['folds'][sym]['EVAL']['valid'],fitted[-66:])
            self.assertEqual([fitted[-k][:7] for k in WINDOWS.values()],
                             ['2025-07','2025-04','2025-01','2024-10','2024-07','2024-01'])

    def test_full_matrix(self):
        fits = self.r['fits']
        strategies = self.r['strategies']
        self.assertEqual(Counter(r['symbol'] for r in fits.values()),{'IM':4914,'ETF':5040})
        self.assertEqual(Counter(r['symbol'] for r in strategies),{'IM':9680,'ETF':9989})
        self.assertEqual(Counter(r['signal_mode'] for r in strategies),
                         {'normal':9704,'zero':9491,'blind':474})
        self.assertEqual(sum(s['method_id']=='E0' for s in strategies),2)
        self.assertEqual(sum(s['variant']=='make' for s in strategies),2)
        self.assertEqual(len(SOURCES),20)
        uses = Counter(r['fit_id'] for r in strategies)
        for key,meta in fits.items():
            self.assertEqual(uses[key],1 if meta['source']=='blind' else 2)
        for s in strategies:
            self.assertEqual(s['batch'].startswith('oracle_'),s['source']=='oracle')
            self.assertTrue(s['method_id'] not in (['PPO-06','PPO-07','E5'] if s['symbol']=='IM'
                                                     else ['PPO-02','E3','E4']))
            if s['fit_id']:
                for k in ('source','symbol','policy_seed','window','method','variant'):
                    self.assertEqual(s[k],fits[s['fit_id']][k])

    def test_seeds_and_batches(self):
        other = registry('fixed',32)
        self.assertEqual(other['fits'],self.r['fits'])
        self.assertEqual([s['strategy_id'] for s in other['strategies']],
                         [s['strategy_id'] for s in self.r['strategies']])
        for sym in SYMBOLS:
            seeds = [(m['predictor_seed'],m['policy_seed']) for m in other['fits'].values()
                     if m['symbol']==sym and m['window']=='D6' and m['source_kind']=='P6'
                     and m['method_id']=='PPO-00' and m['variant']=='matched']
            self.assertCountEqual(seeds,[(i,j) for i in range(3) for j in range(3)])

