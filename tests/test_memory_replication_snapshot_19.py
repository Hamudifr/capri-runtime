import json,unittest
from capri_runtime.memory_replication_snapshot import snapshot_provider,plan_provider_replication
class P:
    def __init__(self,rows): self.rows=rows
    def export_json(self): return json.dumps(self.rows,sort_keys=True)
def row(mid="m1",status="active",content="x",updated="2026-12-19T10:00:00+00:00"):
    return {"memory_id":mid,"title":"t","content":content,"record_type":"fact","scope":"s","sensitivity":"low","source":"test","confidence":"high","retention":"keep","tags":[],"created_at":updated,"updated_at":updated,"expires_at":None,"status":status,"supersedes_id":None}
class T(unittest.TestCase):
    def test_in_sync_and_copy(self):
        a=P([row()]); self.assertEqual(plan_provider_replication(a,a).actions[0].kind,"in_sync")
        self.assertEqual(plan_provider_replication(a,P([])).actions[0].kind,"copy_to_target")
    def test_review_status_conflict_and_naive_rejected(self):
        plan=plan_provider_replication(P([row(status="review")]),P([row()]))
        self.assertEqual(plan.actions[0].kind,"conflict")
        with self.assertRaises(ValueError): snapshot_provider(P([row(updated="2026-12-19T10:00:00")]))
    def test_digest_excludes_status_updated(self):
        a=snapshot_provider(P([row()]))[0]; b=snapshot_provider(P([row(status="archived",updated="2026-12-19T11:00:00+00:00")]))[0]
        self.assertEqual(a.payload_sha256,b.payload_sha256)
if __name__=="__main__": unittest.main()
