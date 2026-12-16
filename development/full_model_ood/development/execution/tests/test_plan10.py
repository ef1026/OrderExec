"""Hand-computable CSCV examples, direct parent checks, restart and ownership tests."""
import unittest
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from development.execution.experiments.plan10 import run as R,contract as C,selection as S,statistics as A
from development.execution.common.partitions import publish,write,verify


class TestCSCV(unittest.TestCase):
    def pair(self,x,f=None):
        a=np.array(x,float)
        frame=S.evaluate(a,np.zeros_like(a,int) if f is None else np.array(f),'quality')
        return frame,S.summarize(frame,*a.shape)

    def test_first_last_and_negative(self):
        for right,expected in [([3,2,1],0),([1,2,3],1)]:
            frame,stats=self.pair(np.array([[3,2,1],right]).T)
            self.assertEqual(stats['strict'],expected)
        self.assertEqual(self.pair([[-1,-1],[-2,-2]])[1]['not_better'],1)

    def test_tied_median(self):
        frame,r=self.pair(np.ones((3,2)))
        self.assertEqual((r['strict'],r['median'],r['inclusive']),(0,1,1))
        self.assertTrue((frame.logit==0).all())
        self.assertTrue((frame.weight==1/3).all())
        np.testing.assert_array_equal(S.rank(np.array([1.8,.9,0])*1e-10),[1.5,1.5,3])
        frame,r=self.pair([[2,1],[2,3],[0,2]])
        self.assertEqual(r['strict'],.25)
        self.assertEqual(frame.loc[frame.split_id==0,'weight'].tolist(),[.5,.5])

    def test_evaluation_cannot_choose(self):
        x=[[2,0],[1,9],[0,-1]]
        f=np.array([[0,15],[0,0],[0,0]])
        a,r=self.pair(x,f)
        b,_=self.pair([[2,6],[1,0],[0,6]])
        self.assertEqual(a.winner.iloc[0],b.winner.iloc[0])
        self.assertEqual(a['rank'].iloc[0],2)
        self.assertEqual(r['cvar95'],.5)
        frame,r=self.pair(x,np.ones_like(f))
        self.assertEqual(r['fallback'],1)
        self.assertIsNone(r['strict'])
        self.assertIsNone(r['passed'])
        self.assertTrue(frame['rank'].isna().all())
        _,r=self.pair(x,[[0,1],[0,1],[0,1]])
        self.assertEqual((r['eligible'],r['passed'],r['fallback']),(1,0,.5))

    def test_cuts(self):
        for days in (60,219):
            for n,k in [(6,20),(10,252),(12,924)]:
                c=C.cuts(list(range(days)),n)
                self.assertEqual(len(c['select']),k)
                self.assertEqual(c['edges'],[i*days//n for i in range(n+1)])
                self.assertTrue(np.all(np.bincount(np.ravel(c['select']))==k//2))

    def test_tail_and_direct(self):
        self.assertAlmostEqual(A.tail(np.array([0.]*18+[5.]*2+[8.])),6)
        counts=np.arange(2,15)
        cut=C.cuts(list(range(len(counts))),6)
        x=np.random.default_rng(8).integers(-7,8,(2,2,sum(counts))).astype(float)
        u=(x>2).astype(np.int32)
        expected=A.subset(x,u,counts,cut)
        for j,idx in enumerate(cut['select']):
            edges=cut['edges']
            mask=np.repeat([any(edges[b]<=i<edges[b+1] for b in idx) for i in range(len(counts))],counts)
            for i in range(2):
                for f in range(2):
                    a,b=x[i,f,mask],u[i,f,mask]
                    direct=[a.mean(),a[a>=np.percentile(a,95)].mean(),(b!=0).sum(),b.sum()]
                    np.testing.assert_allclose([v[i,f,j] for v in expected],direct,rtol=0,atol=1e-10)
        with ProcessPoolExecutor(2,mp_context=R.capacity.context()) as p:
            for got in p.map(A.subset,[x,x],[u,u],[counts,counts],[cut,cut]):
                for a,b in zip(expected,got):
                    np.testing.assert_array_equal(a,b)

    def test_end_to_end_and_seeds(self):
        idx=dict(counts=[2]*12,splits={str(n):C.cuts(list(range(12)),n) for n in C.SIZES})
        bench=np.ones((1,2,24))*5
        zero=np.zeros_like(bench,dtype=np.int32)
        ref=A.reference(bench,zero,idx)
        groups=[dict(execution=e,prediction=p,specs=[{'predictor_seed':j} for j in [0,0,1]])
                for e in 'ab' for p in 'cd']
        x=np.broadcast_to(np.array([1.,3.,4.])[:,None,None],(3,2,24)).copy()
        x[:,1]+=.5
        u=np.zeros_like(x,dtype=np.int32)
        u[0,1,0]=100
        gain,flag=A.score(groups[0],x,u,idx,ref)[10]
        np.testing.assert_allclose(gain[0],2)
        np.testing.assert_allclose(gain[1],1.5)
        self.assertEqual((flag[0],flag[-1]),(12,0))
        frame,summary=S.analyze(groups,np.stack([gain]*4),np.stack([flag]*4),10)
        self.assertEqual(len(summary),20)
        self.assertTrue((summary[summary['mode']=='quality'].fallback==.5).all())

    def test_restart_exclusivity_and_release(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()/'run'
            sentinel=root.parent/'other'
            sentinel.write_text('keep')
            with R.claim(root):
                with self.assertRaises(BlockingIOError):
                    with R.claim(root):
                        pass
                with self.assertRaises(ValueError):
                    R.unique_tasks([1,1])
                def fail(folder):
                    raise RuntimeError('simulated interruption')
                with self.assertRaises(RuntimeError):
                    publish(root,'sample',{},fail)
                def ok(folder):
                    write(folder/'summary.json',{'n':1})
                    return {'count':1}
                a=publish(root,'sample',{},ok)
                self.assertEqual(a,publish(root,'sample',{},fail))
                self.assertEqual(a,verify(root,'sample'))
            with R.claim(root):
                self.assertEqual(a,publish(root,'sample',{},fail))
            link=root.parent/'link'
            link.symlink_to(root)
            with self.assertRaises(ValueError):
                with R.claim(link):
                    pass
            self.assertEqual(sentinel.read_text(),'keep')
