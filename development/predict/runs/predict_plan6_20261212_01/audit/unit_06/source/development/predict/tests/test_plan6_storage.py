import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from development.predict.common.plan6_storage import PartitionWriter, verify_partition


class StorageContract(unittest.TestCase):
    def test_failed_attempt_preserved_and_complete_hash_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)/"partition"
            identity = {"schema_hash": "test", "day": "2022-07-22"}
            with self.assertRaises(RuntimeError):
                with PartitionWriter(folder, identity, free_floor=0) as writer:
                    writer.npz("x.npz", {"x": np.arange(3)})
                    raise RuntimeError("simulated interruption")
            self.assertTrue((folder/"attempt_0001/failure.json").exists())
            self.assertFalse((folder/"complete.json").exists())
            with PartitionWriter(folder, identity, free_floor=0) as writer:
                writer.npz("x.npz", {"x": np.arange(4)})
                writer.commit()
            self.assertEqual(verify_partition(folder, identity)["attempt"], "attempt_0002")
            with self.assertRaises(ValueError):
                verify_partition(folder, {**identity, "day": "2022-07-25"})
            with self.assertRaises(FileExistsError):
                with PartitionWriter(folder, identity, free_floor=0):
                    pass
            with (folder/"attempt_0002/x.npz").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaises(ValueError):
                verify_partition(folder, identity)

    def test_active_writer_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)/"partition"
            with PartitionWriter(folder, {}, free_floor=0) as writer:
                with self.assertRaises(RuntimeError):
                    with PartitionWriter(folder, {}, free_floor=0):
                        pass
                writer.npz("data.npz", {"x": np.ones(1)})
                writer.commit()


if __name__ == "__main__":
    unittest.main()
