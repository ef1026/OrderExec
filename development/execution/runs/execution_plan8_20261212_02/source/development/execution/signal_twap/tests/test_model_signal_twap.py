import unittest
from dataclasses import replace
import numpy as np
import evaluate as E
from development.execution.method.signal_twap.executor import SignalTWAP
from development.predict.method.signal_twap.provider import ModelSignals, inputs
from development.execution.tests.test_signal_twap import book_session

NS = E.SEC


class ModelTests(unittest.TestCase):
    def provider(self, symbol='IM'):
        return ModelSignals({'timestamp_ns': np.arange(100, dtype=np.int64)*NS,
                             'ready': np.ones(100, bool), 'reasons': np.zeros(100, np.int8)},
                            np.tile(np.array([1,2,4,8,16,32.]), (100,1)), symbol)

    def test_horizon_mapping_deadline_and_missing_cache(self):
        im = self.provider()
        self.assertEqual(im.get(0, 4, 32*NS), (4., 'model', -1))
        self.assertEqual(im.get(0, 2, 32*NS)[0], 2.)
        etf = self.provider('ETF')
        self.assertEqual(etf.get(0, 12, 96*NS)[0], 4.)
        self.assertEqual(etf.get(0, 6, 96*NS)[0], 2.)
        self.assertEqual(im.get(30*NS, 4, 32*NS)[1], 'beyond_deadline')
        with self.assertRaises(KeyError): im.get(1, 4, 32*NS)

    def test_model_enters_optimizer_and_buy_sell_sign(self):
        targets = []
        for side in ('BUY', 'SELL'):
            order = E.Order('IM', side, 5, 0, 32*NS, 1, .2, 5)
            state = E.State(order); state.tick = E.Tick(0, ((100.,10),), ((100.2,10),),100.,0,0)
            algo = SignalTWAP(32,4,4,4,1,self.provider(),trace=True)
            algo.observe(state)
            self.assertEqual(algo.logs[0]['signal_reason'], 'model')
            targets.append(algo.target)
        self.assertGreater(targets[0],1)
        self.assertEqual(targets[1],0)

    def test_unknown_or_missing_is_fallback_not_model(self):
        p = self.provider(); p.ready[0] = False; p.reasons[0] = 2
        order = E.Order('IM','BUY',5,0,32*NS,1,.2,5)
        state = E.State(order); state.tick = E.Tick(0, ((100.,10),), ((100.2,10),),100.,0,0)
        algo = SignalTWAP(32,4,4,4,1,p,trace=True); algo.observe(state)
        self.assertEqual(algo.target,1)
        self.assertEqual(algo.logs[0]['signal_reason'],'history_not_ready')

    def test_level_one_ignores_deep_books_and_future(self):
        s = replace(book_session(), symbol='ETF')
        clean = inputs([s])
        s.bid[:,1:] = np.nan; s.ask_qty[:,1:] = 0
        dirty = inputs([s])
        np.testing.assert_array_equal(clean[1],dirty[1])
        for g in ('E3','E5'):
            np.testing.assert_array_equal(clean[3][g],dirty[3][g])
        s.bid[120:,0] = 10
        future = inputs([s])
        np.testing.assert_array_equal(clean[1][:120],future[1][:120])
        for g in ('E3','E5'):
            np.testing.assert_array_equal(clean[3][g][:120],future[3][g][:120])

    def test_bad_predictions_are_engineering_failures(self):
        index = {'timestamp_ns': np.array([0]), 'ready': np.array([True]), 'reasons': np.array([0])}
        with self.assertRaises(AssertionError): ModelSignals(index,np.full((1,6),np.nan),'IM')


if __name__ == '__main__':
    unittest.main()
