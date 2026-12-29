import json,unittest
from capri_runtime.memory_replication_report import replication_report
from capri_runtime.memory_replication_snapshot import snapshot_provider, SnapshotError
from tests.test_memory_replication_snapshot_19 import P,row
class T(unittest.TestCase):
    def test_subsecond_ordering(self):
        a=P([row(updated="2026-12-19T10:00:00.100000+00:00",content="a")]); b=P([row(updated="2026-12-19T10:00:00.900000+00:00",content="b")])
        from capri_runtime.memory_replication_snapshot import plan_provider_replication
        self.assertEqual(plan_provider_replication(a,b).actions[0].kind,"copy_to_source")
    def test_malformed(self):
        for rows in ([{"updated_at":"x"}],[{"memory_id":"m"}],["x"],"nope"):
            with self.assertRaises(SnapshotError): snapshot_provider(P(rows))
    def test_report_deterministic(self):
        s=json.dumps([row()]); r1=replication_report(s,"[]"); r2=replication_report(s,"[]")
        self.assertEqual(r1,r2); self.assertTrue(r1["executable"]); self.assertEqual(r1["counts"],{"copy_to_target":1})
if __name__=="__main__": unittest.main()
