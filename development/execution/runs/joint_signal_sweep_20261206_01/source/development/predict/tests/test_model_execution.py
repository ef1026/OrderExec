"""Plan2 signal, cache and replay boundary tests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_p0 import session
from test_experiments import state
from common.features import feature_matrix
from common.labels import forward_labels
from common.market import NS
from method.model_executor.core import registry, commit, completed
from method.model_executor.pipeline import ModelProvider, ModelExecutor, OracleProvider, A, E


class ExecutionTests(unittest.TestCase):
    def test_registry_and_alias_identities(self):
        r=registry()
        self.assertEqual(len(r),166)
        self.assertEqual(sum(x['symbol']=='IM' for x in r),43)
        self.assertEqual(sum(x['symbol']=='ETF' for x in r),123)
        self.assertEqual(len({(x['symbol'],x['model_id']) for x in r if x['model_id']}),96)
        self.assertEqual(len({(x['symbol'],x['strategy_id']) for x in r}),166)

    def test_exact_cache_and_future_label_independence(self):
        s=session(np.arange(100),'ETF'); x,valid,_=feature_matrix(s,'E3',0)
        p=ModelProvider({'timestamp_ns':s.ts,'feature_ready':valid,'invalid_reason':np.where(valid,0,2)},np.ones((valid.sum(),6)))
        self.assertFalse(p.get(59*NS)[0]); self.assertTrue(p.get(99*NS)[0])
        self.assertFalse(forward_labels(s)['valid_mask'][-1].any())
        with self.assertRaises(ValueError):p.get(99*NS+1)
        with self.assertRaises(ValueError):ModelProvider({'timestamp_ns':s.ts,'feature_ready':valid,'invalid_reason':np.zeros(100)},np.ones((valid.sum()-1,6)))
        with self.assertRaises(ValueError):ModelProvider({'timestamp_ns':s.ts,'feature_ready':valid,'invalid_reason':np.zeros(100)},np.full((valid.sum(),6),np.nan))
        self.assertFalse(hasattr(p,'labels'))

    def test_prefix_predictor_and_decision(self):
        raw=session(np.arange(180),'ETF'); raw.bid_qty+=np.arange(180)[:,None]
        changed=deepcopy(raw); changed.ask_qty[91:]*=10
        cut=deepcopy(raw)
        for attr in ('ts','contract','bid','ask','bid_qty','ask_qty'):setattr(cut,attr,getattr(cut,attr)[:91])
        for group in ('E1','E2','E3','E4','E5','E6'):
            x,v,_=feature_matrix(raw,group,.8)
            for other in (changed,cut):
                y,w,_=feature_matrix(other,group,.8)
                np.testing.assert_array_equal(x[:91],y[:91]);np.testing.assert_array_equal(v[:91],w[:91])
            # Deterministic linear predictor fixture: future features never enter current signal.
            p=Mock();p.get.return_value=(True,np.repeat(x[90].mean(),6),0)
            q=Mock();q.get.return_value=(True,np.repeat(y[90].mean(),6),0)
            self.assertEqual(ModelExecutor('ETF','ridge',p).decide(state(symbol='ETF',ts=90)),
                             ModelExecutor('ETF','ridge',q).decide(state(symbol='ETF',ts=90)))

    def test_sign_threshold_cooldown_caps_rounding_reset(self):
        for side,value in [('BUY',.5),('SELL',-.5)]:
            s=state(side);p=Mock();p.get.return_value=(True,np.full(6,value),0)
            algo=ModelExecutor('IM','ridge',p)
            self.assertEqual(algo.decide(s).tif,'IOC')
            s.tick.ts+=2*NS;self.assertEqual(algo.decide(s).tif,'GTC')
            s.tick.ts+=NS;self.assertEqual(algo.decide(s).tif,'IOC')
            algo.reset(s.order);self.assertIsNone(algo.last_cross);self.assertEqual(algo.logs,[])
        s=state();p.get.return_value=(True,np.full(6,.499),0)
        self.assertEqual(ModelExecutor('IM','ridge',p).decide(s).tif,'GTC')
        s.tick.asks=((106.,500),);p.get.return_value=(True,np.full(6,100),0)
        self.assertEqual(ModelExecutor('IM','ridge',p).decide(s).tif,'GTC')
        s.tick.asks=((105.,500),)
        self.assertEqual(ModelExecutor('IM','ridge',p).decide(s).tif,'IOC')
        s=state(symbol='ETF',qty=1_000_000,lot=100);s.tick.asks=((101.,250),)
        self.assertEqual(ModelExecutor('ETF','mlp',p).decide(s).quantity,200)
        s.tick.asks=((101.,99),)
        self.assertEqual(ModelExecutor('ETF','mlp',p).decide(s).tif,'GTC')
        s.tick.asks=((100.,500),);p.get.return_value=(True,np.zeros(6),0)
        self.assertEqual(ModelExecutor('ETF','mlp',p).decide(s).tif,'GTC')

    def test_model_nominal_only_oracle_actual_deadline(self):
        s=state(ts=88);p=Mock();p.get.return_value=(True,np.ones(6),0)
        model=ModelExecutor('IM','ridge',p);model.decide(s)
        self.assertEqual(model.logs[-1]['available_horizons'],[1,2,4,8,16,32])
        oracle=Mock();oracle.get.return_value=(True,np.ones(6),np.ones(6,bool),np.array([89,90,92,96,104,121])*NS)
        algo=ModelExecutor('IM','oracle_feature_ready',oracle);algo.decide(s)
        self.assertEqual(algo.logs[-1]['available_horizons'],[1,2,4,8,16])
        self.assertNotIn('label_valid',model.logs[-1])
        # Force GTC to exercise an empty nominal set, normally preempted by urgent sweep.
        s.tick.ts=s.order.deadline
        with patch.object(A.BestLimit,'decide',return_value=A.Child(1,100.,'GTC','bestlimit')):
            self.assertEqual(model.decide(s).tif,'GTC')
            self.assertEqual(model.logs[-1]['reason'],'no_available_horizon')
        p.get.return_value=(False,None,2)
        s.tick.ts=60*NS
        self.assertEqual(model.decide(s).tif,'GTC')
        self.assertEqual(model.logs[-1]['reason'],'feature_not_ready')
        s.tick.ts=96*NS;p.get.side_effect=AssertionError('urgent accessed predictor')
        self.assertEqual(model.decide(s),A.BestLimit().decide(s))

    def test_off_and_simulator_invariants(self):
        poison=Mock();poison.get.side_effect=AssertionError('off read provider')
        for side in ('BUY','SELL'):
            order=state(side,qty=5).order
            ticks=[E.Tick(i*NS,((100.,10),),((101.,10),),100. if i%2 else 101.,5,500.) for i in range(121)]
            for fill in ('queue','cross'):
                for original,wrapped in [(A.BestLimit(),ModelExecutor('IM','off',poison)),(A.Twap(),A.Twap(**{'interval':5.,'ttl':5.,'urgent':.2}))]:
                    first=E.simulate(order,ticks,original,E.Sim(fill=fill));second=E.simulate(order,ticks,wrapped,E.Sim(fill=fill))
                    self.assertEqual(first[0],second[0])
                    self.assertEqual([tuple(getattr(c,k) for k in c.__slots__) for c in first[1]],
                                     [tuple(getattr(c,k) for k in c.__slots__) for c in second[1]])
                    for c in second[1]:
                        self.assertLessEqual(c.quantity,order.max_child)
                        if c.active is not None:self.assertGreaterEqual(c.active,c.sent+500_000_000)
                    self.assertTrue(all(a.end<=b.sent for a,b in zip(second[1][:-1],second[1][1:])))
        poison.get.assert_not_called()

    def test_commit_integrity_and_interruption(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'data').write_text('partial')
            self.assertFalse(completed(p,'fingerprint'))
            commit(p,'fingerprint');self.assertTrue(completed(p,'fingerprint'))
            with self.assertRaises(ValueError):completed(p,'other')
            (p/'data').write_text('corrupt')
            with self.assertRaises(ValueError):completed(p,'fingerprint')

if __name__=='__main__':unittest.main()

class PairedStatisticsTests(unittest.TestCase):
    def test_weighted_bootstrap_exact_expanded_samples(self):
        from method.model_executor.statistics import bootstrap_distribution,comparison
        cost=np.array([0.,0.,2.,20.,5.,100.,100.]);done=np.array([1,1,1,0,1,0,1.]);days=np.array(['a','a','b','b','b','c','c'])
        expected=[]
        for draw in np.random.default_rng(0).integers(0,3,size=(80,3)):
            rows=np.concatenate([np.flatnonzero(days==d) for d in np.array(['a','b','c'])[draw]])
            values=cost[rows];q=np.quantile(values,.95)
            expected.append([values.mean(),q,values[values>=q].mean(),done[rows].mean()])
        actual=bootstrap_distribution(cost,done,days,80)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
        other=bootstrap_distribution(cost+2,done,days,80)
        result=comparison(cost,cost+2,days,actual,other)
        self.assertAlmostEqual(result['delta_is_bps'],-2.)
        self.assertAlmostEqual(result['cvar95_ci95_low'],-2.)
        self.assertEqual(result['completed_ci95_high'],0.)
        self.assertIsNone(bootstrap_distribution(cost,done,np.repeat('a',7)))

    def test_missing_duplicate_pairing(self):
        from method.model_executor.verification import strict_keys,check_pairing
        from method.oracle_executor.experiment import KEYS
        row=dict(zip(KEYS,['IM','contract','2024-01-02',0,0,120*NS,'BUY',5,'queue']))
        with self.assertRaises(ValueError):strict_keys([row,row])
        with self.assertRaises(ValueError):check_pairing([row],[])
