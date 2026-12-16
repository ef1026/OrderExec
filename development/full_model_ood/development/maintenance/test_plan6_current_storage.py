from pathlib import Path
import tempfile
import unittest

from audit_plan6_current_storage import current_index,sha


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'model.pt';self.path.write_bytes(b'weight')
        self.item={'path':str(self.path),'bytes':6,'sha256':sha(self.path),'retained':True}
        self.original={str(self.path):dict(self.item)}

    def test_retained_and_retired_views_do_not_change_original(self):
        self.assertTrue(current_index(self.original,{})[str(self.path)]['retained'])
        self.path.unlink()
        current=current_index(self.original,{str(self.path):{**self.item,'authorization':'ledger'}})[str(self.path)]
        self.assertFalse(current['retained']);self.assertTrue(current['retained_at_export'])
        self.assertTrue(self.original[str(self.path)]['retained'])

    def test_unauthorized_missing_is_rejected(self):
        self.path.unlink()
        with self.assertRaisesRegex(ValueError,'without matching'):current_index(self.original,{})

    def test_changed_retained_file_is_rejected(self):
        self.path.write_bytes(b'wrong')
        with self.assertRaises(ValueError):current_index(self.original,{})

    def test_wrong_retirement_fingerprint_is_rejected(self):
        self.path.unlink()
        with self.assertRaises(ValueError):current_index(self.original,{str(self.path):{**self.item,'bytes':7}})

    def test_unreported_retirement_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'absent from the report'):current_index(self.original,{'extra':{}})


if __name__=='__main__':unittest.main()
