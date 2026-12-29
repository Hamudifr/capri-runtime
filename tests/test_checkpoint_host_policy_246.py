import unittest
from capri_runtime.checkpoint_host_policy import CheckpointHostPolicy
from capri_runtime.checkpoint_writer import CheckpointWriterError
class T(unittest.TestCase):
    def test_missing_mode(self):
        with self.assertRaises(CheckpointWriterError): CheckpointHostPolicy(mode=None)
        with self.assertRaises(CheckpointWriterError): CheckpointHostPolicy(mode="auto")
    def test_local_only_labelled(self):
        p=CheckpointHostPolicy(mode="local_only"); s=p.status()
        self.assertFalse(s["authentic"]); self.assertIn("local",s["assurance"])
        with self.assertRaises(CheckpointWriterError): p.write_once()
        with self.assertRaises(CheckpointWriterError): CheckpointHostPolicy(mode="local_only",store=object())
    def test_checkpointed_missing_named(self):
        with self.assertRaisesRegex(CheckpointWriterError,"store"): CheckpointHostPolicy(mode="checkpointed")
if __name__=="__main__": unittest.main()
