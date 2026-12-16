"""Integration contract for plan8. Artificial books only, no review outcomes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

import numpy as np
import evaluate as E
from development.execution.common.forecasts import Provider, ordinary
from development.execution.common.plan8_registry import build_algo, registry, digest, SYMBOLS
from development.execution.common.replay import check_keys, replay_case, Timed, instrument
from development.execution.signal_twap.executor import discrete_target
from development.execution.signal_twap.tests.test_signal_twap import book_session
from development.predict.common.features import feature_columns

NS = E.SEC


def book(sym='IM',side='BUY',qty=1):
    im = sym=='IM'
    inst = E.INSTRUMENTS[sym]
    t = 32 if im else 96
    o = E.Order(sym,side,inst.quantity,0,t*NS,inst.lot,inst.tick,inst.max_child)
    w = [E.Tick(i*NS,((100.,qty),),((100.+o.tick,qty),),100.,0,0.) for i in range(t+1)]
    return ('p',o,w,[])


def fake(w, ready=True, ticks=0.):
    ts = np.array([t.ts for t in w])
    return dict(ts=ts,raw=np.full(len(ts),ready),raw_reason=np.full(len(ts),0 if ready else 2),
                IM_E5_ridge=np.full((len(ts) if ready else 0,6),ticks))


class TestPlan8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = registry('synthetic')
        cls.specs = cls.r['strategies']

    def test_matrix(self):
        self.assertEqual(len(self.r['fits']),60)
        for sym,n in zip(SYMBOLS,(97,98)):
            rows = [s for s in self.specs if s['symbol']==sym]
            self.assertEqual(len(rows),n)
            self.assertEqual({(s['policy_seed'],s['predictor_seed']) for s in rows if
                s['method_id']=='E8' and s['source_kind']=='mlp'}, {(i,j) for i in range(3) for j in range(3)})
            for s in rows:
                self.assertEqual(s['batch']=='batch_0002',s['source']=='oracle')
                if s['fit_id'] and s['signal_mode']=='zero':
                    self.assertEqual(1,sum(t['fit_id']==s['fit_id'] and t['signal_mode']=='normal' for t in rows))
        for field in ('policy_seed','predictor_seed','historical','variant','fill'):
            self.assertNotEqual(digest({field:0}),digest({field:1}))

    def test_deadline_and_missing(self):
        _,o,w,_ = book()
        data = fake(w,ticks=1.)
        p = Provider('IM','ridge')
        p.extend(data)
        self.assertEqual(p.vector(0,NS),((1.,0.,0.,0.,0.,0.),(True,False,False,False,False,False),'model'))
        self.assertEqual(p.get(0,1,NS),(1.,'model',-1))
        with self.assertRaises(KeyError):
            p.get(3,1,o.deadline)
        with self.assertRaises(ValueError):
            Provider('IM','ridge').extend(dict(data,IM_E5_ridge=np.ones((1,6))))
        with self.assertRaises(ValueError):
            p.extend(data)
        a = Provider('IM','oracle',zero=True)
        a.extend(dict(data,raw_target_ticks=np.ones((33,6)),raw_valid_mask=np.ones((33,6),bool),
                      raw_matched_time_ns=np.full((33,6),NS+1)))
        self.assertFalse(any(a.vector(0,NS)[1]))
        self.assertEqual(a.get(0,1,NS+1),(0.,'zero',NS+1))
        self.assertEqual(a.get(0,1,NS)[1],'matched_after_deadline')

    def test_causal_matrix(self):
        class Stub:
            metadata = dict(columns=feature_columns('E5'))
            def predict(self,x):
                return x[:,:6]
        s = book_session()
        late = s.bid_qty.copy()
        late[121:] *= 100
        values = []
        for session in (s,replace(s,bid_qty=late)):
            arrays,_ = ordinary('IM',[session],np.arange(121),dict(ts=s.ts[:121]),
                {'IM_E5_ridge':dict(symbol='IM',gate='raw',group='E5',decay=0.)},{'IM_E5_ridge':Stub()})
            self.assertFalse(set(arrays)&{'target_ticks','valid_mask','matched_time_ns'})
            values.append(arrays['IM_E5_ridge'])
        np.testing.assert_array_equal(*values)

    def test_e1_rounding(self):
        self.assertEqual([discrete_target(5,1,1,2,x,16,1,.5) for x in (-3.21,-3.19,3.19,3.21)],
                         [1,2,2,3])
        for g,b,want in [(4,2,125000),(5,2.7,147500)]:
            spec = next(s for s in self.specs if s['symbol']=='ETF' and s['source']=='zero'
                        and s['parameters']==dict(gamma=g,xi_scale=b))
            case = book('ETF',qty=10000)
            for ready in (True,False):
                p = Provider('ETF','zero')
                p.extend(fake(case[2],ready))
                a = build_algo(spec,p)
                E.simulate(case[1],case[2],a,E.Sim())
                self.assertEqual(a.logs[0]['target'],want if ready else 62500)

    def test_reset_skip_latency_and_cleanup(self):
        case = book()
        _,o,w,_ = case
        base = self.specs[0]
        a = build_algo(base)
        E.simulate(o,[w[1],w[6],w[7],w[-1]],a,E.Sim(latency_ms=6000))
        self.assertEqual([x['slot'] for x in a.logs],[0,3])
        self.assertEqual(a.logs[0]['delay_ns'],NS)
        b = build_algo(base)
        short = (case[0],o,[w[0],w[-1]],[])
        row = replay_case(a,short,'E0','queue')[0]
        self.assertEqual(row,replay_case(b,short,'E0','queue')[0])
        self.assertEqual(row['unfilled'],4)
        self.assertFalse(row['completed'])
        self.assertAlmostEqual(row['is_ticks'],.5)
        self.assertEqual(len(a.logs),1)

    def test_independent_replays_and_causality(self):
        case = book()
        p = Provider('IM','ridge')
        p.extend(fake(case[2]))
        specs = [s for s in self.specs if s['symbol']=='IM' and not s['historical'] and
                 s['source'] in ('none','ridge') and s['method_id'] in ('E0','E1','E2','E6')]
        def simulate(spec,fill='queue',current=case):
            q = Timed(p)
            a = instrument(build_algo(spec,q),q,False)
            row,_,detail = replay_case(a,current,spec['method_id'],fill,True)
            return row['behavior_hash'],[(d['ts'],d['target']) for d in detail['windows']]
        expected = list(map(simulate,specs))
        self.assertEqual(expected[0][0],expected[1][0])
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(expected,list(pool.map(simulate,specs)))
        for i,s in enumerate(specs):
            self.assertEqual(expected[i],simulate(s,'cross'))
            short = (case[0],case[1],case[2][:9],[])
            self.assertEqual([v for v in expected[i][1] if v[0]<=8*NS],simulate(s,current=short)[1])

    def test_keys(self):
        spec = self.specs[0]
        p = dict(symbol='IM',contract='x',day='d',nominal_ns=1,start_ns=1,deadline_ns=2,
                 side='BUY',quantity=5,parent_id='p')
        rows = [dict(p,strategy_id=spec['strategy_id'],fill=f,behavior_hash='x',target_hash='t',
                     is_bps=0.,completed=True,unfilled=0) for f in ('queue','cross')]
        check_keys([p],[spec],rows)
        for bad in (rows[:1],rows+rows[:1],[rows[0],dict(rows[1],side='SELL')]):
            with self.assertRaises(ValueError):
                check_keys([p],[spec],bad)


    def test_concurrent_capacity(self):
        from development.execution.common.admission import available,GIB
        p6 = dict(ram=30*GIB,cpu=2,disk=5*GIB)
        state = dict(plan6=p6,available=200*GIB,total=400*GIB,disk=25*GIB)
        self.assertEqual(available(state,10*GIB,4,6*GIB),2)
        self.assertEqual(available(state,10*GIB+1,4,6*GIB),0)
        for key,value in [('cpu',4),('ram',124*GIB),('unknown',True),('age_s',125)]:
            self.assertEqual(available(dict(state,plan6={**p6,key:value}),1,4,6*GIB),0)

    def test_e0_signal_coverage(self):
        from development.execution.common.replay import e0_coverage
        case = book()
        provider = Provider('IM','ridge')
        provider.extend(fake(case[2]))
        rows = e0_coverage('IM',[case],{('ridge',False,'normal'):provider})
        self.assertEqual(rows[0]['valid'],rows[0]['eligible'])
        self.assertEqual(rows[0]['zeros'],rows[0]['valid'])
        self.assertEqual(rows[-1]['valid'],1)

