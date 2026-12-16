import unittest
import pandas as pd
from development.execution.local_run import GAMMA,B_VALUES,registry
from development.execution.local_analysis import neighborhood,choose_unit

class LocalTests(unittest.TestCase):
    def grid(self):
        return pd.DataFrame([dict(grid_i=i,grid_j=j,gamma=g,xi_scale=b,passes=True,saving_bps=1.)
          for i,g in enumerate(GAMMA) for j,b in enumerate(B_VALUES)])

    def test_registry_and_references(self):
        r=registry();self.assertEqual(len(r),4052)
        self.assertEqual(sum(x['provenance']=='new' for x in r),3942)
        for scheme in ('A','B'):
            self.assertEqual(sum(x['scheme']==scheme and x['kind']=='oracle' for x in r),225)
        self.assertEqual(sum(x['old_parameter'] for x in r),20)

    def test_wide_neighbors_not_only_adjacent(self):
        i,j=GAMMA.index(8),B_VALUES.index(2.5)
        n,ok=neighborhood(i,j);self.assertTrue(ok)
        self.assertIn((GAMMA.index(6),j),n);self.assertIn((GAMMA.index(12),j),n)
        self.assertIn((i,B_VALUES.index(2)),n);self.assertIn((i,B_VALUES.index(3)),n)
        self.assertFalse(neighborhood(0,j)[1])

    def test_flat_ties_and_null(self):
        f=self.grid();d,w,mode=choose_unit(f)
        self.assertEqual(w,(13,1));self.assertEqual(mode,'complete_neighborhood')
        self.assertEqual(w,choose_unit(f.sample(frac=1,random_state=1))[1])
        f['passes']=False;f.loc[(f.grid_i==6)&(f.grid_j==6),'passes']=True
        self.assertIsNone(choose_unit(f)[1]);self.assertIsNotNone(choose_unit(f,legacy=True)[1])

    def test_isolated_peak_does_not_win(self):
        f=self.grid();f['saving_bps']=.5
        f.loc[(f.grid_i==0)&(f.grid_j==0),'saving_bps']=100
        self.assertNotEqual(choose_unit(f)[1],(0,0))
        with self.assertRaises(AssertionError):choose_unit(f.iloc[:-1])

if __name__=='__main__':unittest.main()
