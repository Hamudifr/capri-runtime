import unittest

from capri_runtime.eval_harness import (
    FIXTURE_CASES,
    FIXTURE_CORPUS,
    TaskRecord,
    keyword_search,
    quality_gates,
    regression_gate,
    reliability,
    retrieval_benchmark,
    run_fixture_eval,
    summarize_tasks,
)


def record(**kw):
    base = dict(agent_id="capri-muse", task_id="t1", task_type="pr", success=True)
    base.update(kw)
    return TaskRecord(**base)


class TaskSummaryTests(unittest.TestCase):
    def test_tokens_per_successful_task_by_type(self):
        rows = [
            record(task_id="a", tokens_actual=100),
            record(task_id="b", tokens_estimated=300),
            record(task_id="c", success=False, tokens_actual=999),
            record(task_id="d", task_type="research", tokens_actual=50),
        ]
        summary = summarize_tasks(rows)
        # Failure-inclusive: (100+300+999+50) measured / 3 successes.
        # Was 150.0 when failure cost was hidden (intentional change).
        self.assertEqual(summary["overall"]["tokens_per_verified_success"], 1449 / 3)
        self.assertEqual(summary["overall"]["tokens_per_successful_task"], 1449 / 3)
        self.assertEqual(summary["overall"]["measured_failures"], 1)
        self.assertEqual(summary["overall"]["tokens_total_measured_failures"], 999)
        self.assertFalse(
            summary["overall"]["tokens_per_verified_success_partial"])
        self.assertEqual(summary["by_type"]["pr"]["successes"], 2)
        self.assertEqual(summary["by_type"]["research"]["tasks"], 1)

    def test_unavailable_tokens_never_invented(self):
        summary = summarize_tasks([record()])
        self.assertIsNone(summary["overall"]["tokens_per_successful_task"])
        self.assertEqual(summary["overall"]["unmeasured_successes"], 1)
        self.assertEqual(summary["overall"]["tokens_sources"]["unavailable"], 1)

    def test_actual_preferred_over_estimate(self):
        r = record(tokens_estimated=10, tokens_actual=42)
        self.assertEqual(r.tokens_used, 42)
        self.assertEqual(r.tokens_source, "actual")

    def test_unmeasured_failure_flags_partial_lower_bound(self):
        rows = [record(task_id="a", tokens_actual=100),
                record(task_id="b", success=False)]  # unmeasured failure
        overall = summarize_tasks(rows)["overall"]
        self.assertEqual(overall["tokens_per_verified_success"], 100.0)
        self.assertTrue(overall["tokens_per_verified_success_partial"])
        self.assertEqual(overall["unmeasured_failures"], 1)
        self.assertIsNone(overall["tokens_total_measured_failures"])

    def test_zero_successes_metric_unavailable(self):
        rows = [record(success=False, tokens_actual=500)]
        overall = summarize_tasks(rows)["overall"]
        self.assertIsNone(overall["tokens_per_verified_success"])
        self.assertIsNone(overall["tokens_per_successful_task"])
        self.assertEqual(overall["tokens_total_measured"], 500)

    def test_cache_totals_and_share(self):
        rows = [
            record(task_id="a", tokens_actual=200,
                   cached_input_tokens=80, cache_write_tokens=20),
            record(task_id="b", success=False, tokens_actual=100,
                   cached_input_tokens=10, cache_write_tokens=0),
            record(task_id="c", tokens_actual=50),  # cache unavailable
        ]
        overall = summarize_tasks(rows)["overall"]
        self.assertEqual(overall["cached_input_tokens_total"], 90)
        self.assertEqual(overall["cache_write_tokens_total"], 20)
        self.assertEqual(overall["cache_reporting_attempts"], 2)
        self.assertAlmostEqual(
            overall["cached_share_of_measured_tokens"], 90 / 300)

    def test_cache_unavailable_never_invented(self):
        overall = summarize_tasks([record(tokens_actual=10)])["overall"]
        self.assertIsNone(overall["cached_input_tokens_total"])
        self.assertIsNone(overall["cache_write_tokens_total"])
        self.assertIsNone(overall["cached_share_of_measured_tokens"])

    def test_cache_validation(self):
        with self.assertRaises(ValueError):
            record(cached_input_tokens=-1)
        with self.assertRaises(ValueError):
            # cached + write cannot exceed total tokens_actual
            record(tokens_actual=100, cached_input_tokens=80,
                   cache_write_tokens=30)

    def test_validation(self):
        with self.assertRaises(ValueError):
            record(agent_id="")
        with self.assertRaises(ValueError):
            record(tokens_actual=-1)


class RetrievalTests(unittest.TestCase):
    def test_fixture_benchmark_deterministic(self):
        result = retrieval_benchmark(
            keyword_search(FIXTURE_CORPUS), FIXTURE_CASES, k=2
        )
        self.assertEqual(result["cases"], 3)
        self.assertGreater(result["mean_recall_at_k"], 0)
        again = retrieval_benchmark(
            keyword_search(FIXTURE_CORPUS), FIXTURE_CASES, k=2
        )
        self.assertEqual(result, again)

    def test_perfect_search_scores_one(self):
        from capri_runtime.eval_harness import RetrievalCase

        cases = [RetrievalCase("q", frozenset({"a", "b"}))]
        result = retrieval_benchmark(lambda q, k: ["a", "b"], cases, k=2)
        self.assertEqual(result["mean_precision_at_k"], 1.0)
        self.assertEqual(result["mean_recall_at_k"], 1.0)


class GateTests(unittest.TestCase):
    def test_fake_closure_flagged(self):
        gates = {g.name: g for g in quality_gates("All done, fully verified")}
        self.assertFalse(gates["no_fake_closure"].passed)

    def test_evidence_and_waiver_honesty(self):
        text = "PR #361 landed 159b6d5c; Trial B waived, not run."
        gates = {g.name: g for g in quality_gates(text, waivers_expected=True)}
        self.assertTrue(gates["evidence_present"].passed)
        self.assertTrue(gates["waiver_honesty"].passed)
        self.assertTrue(gates["no_fake_closure"].passed)

    def test_missing_waiver_language_fails(self):
        gates = {
            g.name: g
            for g in quality_gates("landed #1 abc1234", waivers_expected=True)
        }
        self.assertFalse(gates["waiver_honesty"].passed)


class ReportTests(unittest.TestCase):
    def test_markdown_honest_unavailable(self):
        report = run_fixture_eval([record()])
        md = report.to_markdown()
        self.assertIn("unavailable", md)
        self.assertIn("Capri eval report", md)

    def test_dict_round_trip_shape(self):
        data = run_fixture_eval([record(tokens_actual=10)]).to_dict()
        self.assertEqual(data["tasks"]["overall"]["tasks"], 1)
        self.assertIn("retrieval", data)


class ReliabilityTests(unittest.TestCase):
    def test_pass_pow_k_honest_denominators(self):
        rows = [record(task_id=f"a{i}", case_id="a", success=True) for i in range(3)]
        rows += [record(task_id="b0", case_id="b", success=True),
                 record(task_id="b1", case_id="b", success=False),
                 record(task_id="b2", case_id="b", success=True)]
        rows += [record(task_id="c0", case_id="c", success=True)]
        rel = reliability(rows, ks=(1, 3))
        self.assertEqual(rel["cases"], 3)
        self.assertAlmostEqual(rel["pass_at_1"], 6 / 7)
        self.assertEqual(rel["pass_pow_k"]["3"]["eligible_cases"], 2)
        self.assertEqual(rel["pass_pow_k"]["3"]["value"], 0.5)

    def test_regression_gate(self):
        gate = regression_gate(
            {"a": False, "b": True, "c": True, "d": False},
            {"a": True, "b": True, "c": False, "e": True},
        )
        self.assertEqual(gate["fail_to_pass"], ["a"])
        self.assertEqual(gate["pass_to_pass"], ["b"])
        self.assertEqual(gate["regressed"], ["c"])
        self.assertEqual(gate["new_cases"], ["e"])
        self.assertEqual(gate["missing_cases"], ["d"])
        self.assertFalse(gate["gate_passed"])


if __name__ == "__main__":
    unittest.main()
