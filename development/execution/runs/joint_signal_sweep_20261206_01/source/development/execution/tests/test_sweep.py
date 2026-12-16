import json
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
import evaluate as E
from development.execution.experiment import behavior_hash, dump, sha, verify_partition
from development.execution.sweep_run import GRID, ROOT, PRIOR, RecordedSignal, registry, check_lock
from development.execution.sweep_analysis import choose_unit, paired_points, grid_points, neighbors
from development.execution.method.signal_twap.executor import discrete_target, SignalTWAP, ScheduledIOC
from development.execution.tests.test_signal_twap import Constant


def replay_case(args):
    g,b=args
    o=E.Order('IM','BUY',5,0,32*E.SEC,1,.2,5)
    ticks=[E.Tick(i*E.SEC//2,((100.,1),),((100.2,1),),100.,1,100.) for i in range(65)]
    a=RecordedSignal(32,4,4,g,b,Constant(.3),trace=True)
    result=E.simulate(o,ticks,a,E.Sim())
    expected=E.simulate(o,ticks,SignalTWAP(32,4,4,g,b,Constant(.3)),E.Sim())
    assert behavior_hash(*result)==behavior_hash(*expected)
    return behavior_hash(*result)


class SweepTests(unittest.TestCase):
    def grid(self,passed=True):
        return pd.DataFrame([dict(grid_i=i,grid_j=j,gamma=g,xi_scale=b,
            passes=passed,saving_bps=1.) for i,g in enumerate(GRID) for j,b in enumerate(GRID)])

    def test_registry(self):
        old=json.loads((ROOT/PRIOR/'manifest.json').read_text())
        regs=registry(old['registry'])
        for sym in ('IM','ETF'):
            for scheme in ('A','B'):
                self.assertEqual(sum(r['symbol']==sym and r['scheme']==scheme for r in regs),442)
        self.assertEqual(sum(r['old_parameter'] for r in regs),40)

    def test_full_grid_integer_and_ties(self):
        rng=np.random.default_rng(4)
        for lot,q in [(1,5),(100,1000000)]:
            for g in GRID:
                for b in GRID:
                    for _ in range(3):
                        f,s=rng.integers(0,q//lot+1,2)*lot;c=float(rng.uniform(.1,4));a=float(rng.normal())
                        values=np.arange(f,q+lot,lot);loss=g*((values-s)/q)**2-(b*(c+a)-c)*values/q
                        expected=int(values[np.argmin(loss)])
                        self.assertEqual(discrete_target(q,lot,f,s,a,g,b,c),expected)
        # Binary-exact equality: decimal 0.1 introduces unequal floating objectives.
        self.assertEqual(discrete_target(8,1,0,4,.125,1,1,0),4)

    def test_zero_all_gamma(self):
        for symbol,duration,ints,tail in [('IM',32,(2,4),4),('ETF',96,(6,12),12)]:
            inst=E.INSTRUMENTS[symbol]
            for side in ('BUY','SELL'):
                for interval in ints:
                    o=E.Order(symbol,side,inst.quantity,0,duration*E.SEC,inst.lot,inst.tick,inst.max_child)
                    ticks=[E.Tick(i*E.SEC//2,((100.,2*inst.lot),),((100.+inst.tick,2*inst.lot),),100.,inst.lot,100.) for i in range(duration*2+1)]
                    ref=behavior_hash(*E.simulate(o,ticks,ScheduledIOC(duration,interval,tail),E.Sim()))
                    for g in GRID:
                        actual=E.simulate(o,ticks,RecordedSignal(duration,interval,tail,g,1,None,zero=True),E.Sim())
                        self.assertEqual(behavior_hash(*actual),ref)

    def test_recording_parallel_and_batch_order(self):
        jobs=[(g,b) for g in GRID for b in GRID]
        serial=[replay_case(x) for x in jobs]
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
            parallel=list(pool.map(replay_case,jobs))
        self.assertEqual(serial,parallel)
        self.assertEqual(serial,list(reversed([replay_case(x) for x in reversed(jobs)])))

    def test_four_gates(self):
        base=dict(mean_is_bps=1.,cvar95_is_bps=2.,incomplete=1,unfilled=100,completion=.99)
        good={**base,'mean_is_bps':.9}
        self.assertTrue(paired_points(good,base)['passes'])
        for changed in [{'mean_is_bps':1.},{'cvar95_is_bps':2.1},{'incomplete':2},{'unfilled':101}]:
            self.assertFalse(paired_points({**good,**changed},base)['passes'])

    def test_neighborhood_priority_and_null(self):
        f=self.grid();f.loc[(f.grid_i==0)&(f.grid_j==0),'saving_bps']=100
        d,w,mode=choose_unit(f)
        self.assertEqual(w,(5,2));self.assertEqual(mode,'complete_neighborhood')
        self.assertEqual(choose_unit(f.sample(frac=1,random_state=2))[1],w)
        self.assertEqual(len(neighbors(0,0)),3);self.assertEqual(len(neighbors(0,3)),4)
        f=self.grid(False);self.assertIsNone(choose_unit(f)[1])
        f.loc[0,'passes']=True
        self.assertEqual(choose_unit(f)[1],(0,0));self.assertEqual(choose_unit(f)[2],'isolated_or_boundary')
        with self.assertRaises(AssertionError):choose_unit(f.iloc[:-1])
        with self.assertRaises(AssertionError):choose_unit(pd.concat([f.iloc[:-1],f.iloc[:1]]))

    def test_seed_gate_not_mean(self):
        # Explicitly test family eligibility even when the average improvement is positive.
        from development.execution.sweep_analysis import stats, MEANS, COUNTERS
        records=[]
        for seed in range(3):
            p=pd.DataFrame(dict(is_bps=[1.,2.,2.,5.],completed=[True]*4,unfilled=[0]*4,signal_updates=[1]*4))
            for k in MEANS+COUNTERS:
                if k not in p:p[k]=1.
            r=stats(p)
            records.append(dict(split='validation',fill='queue',unit='u',symbol='IM',scheme='A',kind='model',group='E3',
                method='mlp',grid_i=0,grid_j=0,gamma=.25,xi_scale=.25,seed=seed,**r,
                saving_bps=1.,cvar_saving_bps=1.,completion_delta_pp=0.,unfilled_reduction=0.,passes=seed!=2,
                gate_mean=True,gate_tail=True,gate_completion=seed!=2,gate_quantity=True))
        f=pd.DataFrame(records);self.assertFalse(grid_points(f).iloc[0].passes)
        with self.assertRaises(AssertionError):grid_points(f.iloc[:2])
        with self.assertRaises(AssertionError):grid_points(pd.concat([f.iloc[:2],f.iloc[:1]]))

    def test_lock_and_partial_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);m={'identity':'id'}
            with self.assertRaises(FileNotFoundError):check_lock(out,m)
            dump(out/'selection.json',{'development_only':True})
            (out/'input').write_text('development')
            dump(out/'selection.lock.json',dict(identity='id',selection_sha256=sha(out/'selection.json'),inputs={'input':sha(out/'input')}))
            check_lock(out,m)
            (out/'input').write_text('changed')
            with self.assertRaises(AssertionError):check_lock(out,m)
            part=out/'part';part.mkdir();(part/'rows.tmp').write_text('interrupted')
            self.assertIsNone(verify_partition(part,'id'))
            (part/'rows').write_text('complete')
            dump(part/'complete.json',dict(identity='id',files={'rows':sha(part/'rows')}))
            self.assertIsNotNone(verify_partition(part,'id'))
            (part/'rows').write_text('corrupt')
            with self.assertRaises(AssertionError):verify_partition(part,'id')


if __name__=='__main__':unittest.main()
