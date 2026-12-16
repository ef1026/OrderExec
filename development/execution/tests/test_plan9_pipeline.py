"""Cross-stage regression checks for capacity, checkpoints and dispatch."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from threading import BoundedSemaphore

import numpy as np
from development.execution.common import ppo9
from development.execution.common.partitions import publish, verify
from development.execution.common.plan8_registry import read,sha
from development.execution.experiments.plan9 import workers,dispatch,signals
from development.execution.tests.test_ppo9 import cases,Provider


class PipelineTests(TestCase):
    def test_stale_scheduler_is_not_completion(self):
        from development.execution.experiments.plan9.run import await_predict
        with TemporaryDirectory() as td:
            root=Path(td)
            (root/'scheduler.lock').touch()
            with self.assertRaisesRegex(RuntimeError,'exited'):
                await_predict(root)

    def test_allocation(self):
        g=dispatch.GIB
        status=dict(free=40*g,available=280*g,total=740*g,shared_free=30*g,prior_workers=1)
        self.assertEqual(dispatch.allowed(status,8*g,4*g,48,20*g),30)
        self.assertEqual(dispatch.allowed(status,8*g,4*g,48,27*g),0)
        self.assertEqual(dispatch.allowed(dict(status,available=150*g),0,4*g,48,3*g),0)
        self.assertEqual(dispatch.allowed(dict(status,shared_free=3*g),0,4*g,48,3*g),0)

    def test_guarded_views(self):
        sym='IM'
        view=dict(ts=np.array([100]),raw=np.array([True]),raw_reason=np.array([0]),
                  P0=np.arange(6,dtype=float).reshape(1,-1))
        with self.assertRaises(ValueError):
            signals.provider(sym,'oracle',[view])
        with self.assertRaises(ValueError):
            signals.provider(sym,'P0',[dict(view,raw_valid_mask=True)])
        normal=signals.provider(sym,'P0',[view])
        zero=signals.provider(sym,'P0',[view],True)
        x,mask,_=normal.vector(100,100+4*10**9)
        self.assertEqual(x,(0.,1.,2.,0.,0.,0.))
        self.assertEqual(mask,(True,True,True,False,False,False))
        self.assertEqual(zero.vector(100,100+4*10**9)[:2],((0.,)*6,mask))

    def test_partition_checkpoint(self):
        samples=cases('ETF')
        p=Provider('ETF')
        token=BoundedSemaphore(1)
        with TemporaryDirectory() as td:
            root=Path(td)
            job='fit/ppo_continuous/ETF/example'
            args=dict(spec='P1_s0',days='fixture')
            def first(folder):
                ppo9.fit(7,samples,p,folder,2,epochs=1,writer=token)
                raise RuntimeError('intentional post-epoch interruption')
            with self.assertRaisesRegex(RuntimeError,'intentional'):
                publish(root,job,args,first)
            def second(folder):
                workers.recover(root,job,folder,args)
                self.assertEqual(read(folder/'restored.json')['history'],1)
                return ppo9.fit(7,samples,p,folder,2,epochs=2,writer=token)
            actual=publish(root,job,args,second)
            self.assertEqual(verify(root,job,args),actual)
            expected=ppo9.fit(7,samples,p,root/'serial',2,epochs=2)
            self.assertEqual(actual['result']['weights_sha256'],expected['weights_sha256'])
            for h in read(root/job/'training.json')['epochs']:
                f=root/job/h['beta_file']
                self.assertEqual(sha(f),h['beta_sha256'])
                with np.load(f,allow_pickle=False) as f:
                    a=f['samples']
                    self.assertEqual(len(a),h['beta_samples'])
                    self.assertTrue(np.isfinite(a['log_prob']).all())
                    self.assertTrue(((a['fraction']>0)&(a['fraction']<1)).all())
            with self.assertRaises(ValueError):
                publish(root,job,dict(args,days='other'),second)


    def test_memory_only_beta_identical(self):
        samples=cases('ETF')
        p=Provider('ETF')
        with TemporaryDirectory() as td:
            root=Path(td)
            full=ppo9.fit(7,samples,p,root/'full',2,epochs=2)
            lean=ppo9.fit(7,samples,p,root/'lean',2,epochs=2,retain_samples=False)
            self.assertEqual(full,lean)
            self.assertFalse(list((root/'lean').glob('beta_*')))
            for a,b in zip(read(root/'full/training.json')['epochs'],read(root/'lean/training.json')['epochs']):
                self.assertEqual(a['trajectory_sha256'],b['trajectory_sha256'])
                self.assertEqual(a['beta_samples'],b['beta_samples'])
                self.assertNotIn('beta_file',b)


    def test_host_memory_and_load(self):
        g=dispatch.GIB
        snap=dict(free=55*g,shared_free=300*g,prior_workers=0,total=743*g,available=589*g,
                  cpu_count=256,load=20,io_stall=0)
        self.assertEqual(dispatch.allowed(snap,6*g,6*g,64,18*g),63)
        self.assertEqual(dispatch.allowed(dict(snap,available=440*g),6*g,6*g,64,18*g),41)
        self.assertEqual(dispatch.allowed(dict(snap,load=250),6*g,6*g,64,18*g),8)
        self.assertEqual(dispatch.allowed(dict(snap,free=27*g),6*g,6*g,64,18*g),0)

    def test_packing_before_expansion(self):
        from development.execution.experiments.plan9.parallel_training import available_card
        g=dict(free=72000,total=73000,own=0,busy=False,project=False,util=0)
        status={i:dict(g) for i in range(6)}
        status[0].update(busy=True)
        self.assertEqual(available_card(status,[],100),1)
        status[1].update(project=True,own=2,util=30,free=67000)
        active=[dict(start=30,card=1)]*2
        self.assertEqual(available_card(status,active,100),1)
        self.assertIsNone(available_card(status,active,35))
        status[1].update(util=91)
        self.assertEqual(available_card(status,active,100),2)
        status[3].update(busy=True,project=True)
        status[4].update(busy=True,project=True)
        self.assertIsNone(available_card(status,active,100))
        status[1].update(util=0,busy=True)
        self.assertIsNone(available_card(status,active,100))


    def test_window_dependency_gate(self):
        from development.execution.experiments.plan9.overlap import dependencies
        from development.execution.experiments.plan9.registry import WINDOWS
        days=list(range(425))
        folds={}
        start=0
        for i,n in enumerate((58,59,64,61,57,60,66),1):
            folds['F'+str(i)]={'output':days[start:start+n]}
            start+=n
        m=dict(dates={'execution_fit':{'IM':days}},folds={'IM':folds})
        for w,n in zip(WINDOWS,(1,2,3,4,5,7)):
            self.assertEqual(dependencies(m,'IM',w),{'F'+str(j) for j in range(8-n,8)})
        folds['F7']['output']=days[-67:]
        with self.assertRaises(ValueError):
            dependencies(m,'IM','D1')


    def test_fold_is_checked_against_populate_receipt(self):
        from development.execution.experiments.plan9.overlap import verify_day
        with TemporaryDirectory() as td:
            root=Path(td)
            day='2024-07-01'
            rel='parents/ETF/'+day
            keys=dict(day=day,symbol='ETF',split='execution_fit')
            proof=publish(root,rel,dict(keys,forecast='hash',manifest='m'),lambda d:dict(keys,fold='F3'))
            args=(root,rel,'hash',day,'ETF')
            self.assertEqual(verify_day(*args,'F3','m'),proof)
            with self.assertRaisesRegex(ValueError,'daily OOF'):
                verify_day(*args,'F2','m')
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                verify_day(root,rel,'other',day,'ETF','F3','m')

