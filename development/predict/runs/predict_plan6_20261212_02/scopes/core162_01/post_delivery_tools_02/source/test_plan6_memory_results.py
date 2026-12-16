from pathlib import Path
import tempfile
import unittest

from audit_plan6_memory_results import check_memory_partition


class MemoryResultsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.meta={'prediction_storage':'memory','identity':{'prediction_storage':'memory'},
            'files':{'statistics.json':{'bytes':90}},'ready_count':3,'raw_output_bytes':72,
            'output_hashes':{'mean_ticks':{'shape':[3,6],'dtype':'float32','sha256':'a'*64}}}

    def test_memory_sizes_derived_from_recorded_shape_and_dtype(self):
        self.assertEqual(check_memory_partition(self.folder,self.meta),(72,90))
        self.meta['raw_output_bytes']=36
        with self.assertRaisesRegex(ValueError,'accounting differs'):check_memory_partition(self.folder,self.meta)

    def test_unregistered_saved_prediction_array_rejected(self):
        attempt=self.folder/'failed_attempt';attempt.mkdir();(attempt/'outputs.npz').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError,'saved in an attempt'):check_memory_partition(self.folder,self.meta)

    def test_false_memory_mode_or_partial_shape_rejected(self):
        self.meta['identity']['prediction_storage']='disk'
        with self.assertRaises(ValueError):check_memory_partition(self.folder,self.meta)
        self.meta['identity']['prediction_storage']='memory';self.meta['output_hashes']['mean_ticks']['shape'][0]=2
        with self.assertRaisesRegex(ValueError,'shape or fingerprint'):check_memory_partition(self.folder,self.meta)


if __name__=='__main__':unittest.main()
