import unittest

from capri_runtime.provider_usage_importer import (
    UsageImportError, parse_csv, parse_jsonl, summarize)

ROW = ('{"task_id":"t1","agent_id":"capri-muse","provider":"p","model":"m",'
       '"event_id":"e1","input_tokens":100,"output_tokens":50,'
       '"cache_read":10,"timestamp":"2026-12-20T12:00:00+01:00"}')
OUT = {"t1": {"success": True}, "t2": {"success": False}}


class ImporterTests(unittest.TestCase):
    def test_jsonl_ok_total_excludes_cache_double_count(self):
        r = parse_jsonl(ROW)
        self.assertEqual(r[0].total_tokens, 150)

    def test_csv_ok(self):
        text = ("task_id,agent_id,provider,model,event_id,input_tokens,"
                "output_tokens,timestamp\n"
                "t1,a,p,m,e1,10,5,2026-12-20T12:00:00+01:00\n")
        self.assertEqual(parse_csv(text)[0].total_tokens, 15)

    def test_estimate_rejected(self):
        with self.assertRaises(UsageImportError):
            parse_jsonl(ROW.replace('"timestamp"', '"estimated":true,"timestamp"'))

    def test_non_provider_source_rejected(self):
        with self.assertRaises(UsageImportError):
            parse_jsonl(ROW.replace('"timestamp"', '"source":"estimate","timestamp"'))

    def test_unattributed_rejected(self):
        with self.assertRaises(UsageImportError):
            parse_jsonl(ROW.replace('"agent_id":"capri-muse",', ''))

    def test_negative_and_float_tokens_rejected(self):
        for bad in ('-1', '1.5', 'true'):
            with self.assertRaises(UsageImportError):
                parse_jsonl(ROW.replace('"input_tokens":100',
                                        f'"input_tokens":{bad}'))

    def test_unknown_field_rejected(self):
        with self.assertRaises(UsageImportError):
            parse_jsonl(ROW.replace('"timestamp"', '"cost_usd":1,"timestamp"'))

    def test_identical_duplicate_deduped_conflicting_fails(self):
        self.assertEqual(len(parse_jsonl(ROW + "\n" + ROW)), 1)
        with self.assertRaises(UsageImportError):
            parse_jsonl(ROW + "\n" + ROW.replace('"input_tokens":100',
                                                 '"input_tokens":101'))

    def test_malformed_json_fails_closed(self):
        with self.assertRaises(UsageImportError):
            parse_jsonl("{not json}")

    def test_summary_none_when_any_attempt_missing_actuals(self):
        s = summarize(parse_jsonl(ROW), OUT)
        self.assertIsNone(s["tokens_per_verified_success"])
        self.assertIn("t2", s["reason"])

    def test_summary_failure_inclusive(self):
        row2 = ROW.replace('"t1"', '"t2"').replace('"e1"', '"e2"')
        s = summarize(parse_jsonl(ROW + "\n" + row2), OUT)
        self.assertEqual(s["total_tokens_all_attempts"], 300)
        self.assertEqual(s["tokens_per_verified_success"], 300.0)

    def test_summary_real_outcomes_stay_null_without_export(self):
        # Real eval-recording tasks, no provider export: honest null.
        outcomes = {"host-gate-d1-d4-20261220": {"success": True},
                    "restore-drill-20261220": {"success": True}}
        s = summarize([], outcomes)
        self.assertIsNone(s["tokens_per_verified_success"])
        self.assertEqual(s["verified_successes"], 2)


if __name__ == "__main__":
    unittest.main()
