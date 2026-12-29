"""Tests for S39 — threat modeling (capri_runtime.threat_model)."""

from __future__ import annotations

import unittest

from capri_runtime.threat_model import (
    STRIDE_CATEGORIES,
    Asset,
    AttackNode,
    DataFlow,
    Threat,
    ThreatModel,
    ThreatModelError,
    TrustBoundary,
    is_attack_feasible,
    min_attack_cost,
    stride_category,
)


class TestSTRIDE(unittest.TestCase):
    def test_all_six_categories(self) -> None:
        self.assertEqual(len(STRIDE_CATEGORIES), 6)
        for name in ("Spoofing", "Tampering", "Repudiation", "Information disclosure",
                     "Denial of service", "Elevation of privilege"):
            self.assertIn(name, STRIDE_CATEGORIES)

    def test_unknown_category(self) -> None:
        with self.assertRaises(ThreatModelError):
            stride_category("Aliens")


class TestAssetsAndThreats(unittest.TestCase):
    def test_asset_weights(self) -> None:
        self.assertEqual(Asset("db", "data", "restricted").weight, 4)
        self.assertEqual(Asset("page", "service", "public").weight, 1)

    def test_invalid_sensitivity(self) -> None:
        with self.assertRaises(ThreatModelError):
            Asset("x", "data", "super-secret")

    def test_threat_priority(self) -> None:
        t = Threat("t1", "Tampering", "db", likelihood=3, impact=2)
        self.assertEqual(t.priority, 6)

    def test_threat_out_of_range_rejected(self) -> None:
        with self.assertRaises(ThreatModelError):
            Threat("t", "Tampering", "db", likelihood=5, impact=1)


class TestThreatModel(unittest.TestCase):
    def _model(self) -> ThreatModel:
        model = ThreatModel("shop")
        model.add_asset(Asset("web", "service", "internal"))
        model.add_asset(Asset("db", "data", "restricted"))
        model.add_boundary(TrustBoundary("user-input"))
        model.add_flow(DataFlow("submit", "web", "db", crosses_boundary=True))
        model.add_threat(Threat("sqli", "Injection" and "Tampering", "db", likelihood=3, impact=3))
        return model

    def test_unprotected_flows(self) -> None:
        model = ThreatModel("m")
        model.add_asset(Asset("web", "service"))
        model.add_asset(Asset("db", "data"))
        model.add_flow(DataFlow("f1", "web", "db", crosses_boundary=True))
        self.assertEqual(model.unprotected_flows(), ["f1"])

        # a threat on the destination closes the gap
        model.add_threat(Threat("t", "Tampering", "db"))
        self.assertEqual(model.unprotected_flows(), [])

    def test_risks_by_priority(self) -> None:
        model = self._model()
        model.add_threat(Threat("low", "Repudiation", "web", likelihood=1, impact=1))
        ordered = model.risks_by_priority()
        self.assertEqual(ordered[0].name, "sqli")  # priority 9 first
        self.assertEqual(ordered[-1].name, "low")

    def test_highest_risk(self) -> None:
        model = self._model()
        self.assertEqual(model.highest_risk().name, "sqli")

    def test_summary(self) -> None:
        model = self._model()
        self.assertIn("shop", model.summary())
        self.assertIn("sqli", model.summary())

    def test_unknown_asset_on_threat_rejected(self) -> None:
        model = ThreatModel("m")
        with self.assertRaises(ThreatModelError):
            model.add_threat(Threat("t", "Tampering", "ghost"))

    def test_unknown_flow_endpoint_rejected(self) -> None:
        model = ThreatModel("m")
        model.add_asset(Asset("web", "service"))
        with self.assertRaises(ThreatModelError):
            model.add_flow(DataFlow("f", "web", "ghost"))


class TestAttackTrees(unittest.TestCase):
    def test_goal_leaf_cost(self) -> None:
        self.assertEqual(min_attack_cost(AttackNode("steal", "goal", cost=5)), 5)

    def test_or_node_takes_minimum(self) -> None:
        root = AttackNode("breach", "or", cost=0, children=[
            AttackNode("phish", "goal", cost=3),
            AttackNode("exploit", "goal", cost=7),
        ])
        self.assertEqual(min_attack_cost(root), 3)

    def test_and_node_sums(self) -> None:
        root = AttackNode("breach", "and", cost=0, children=[
            AttackNode("phish", "goal", cost=3),
            AttackNode("exploit", "goal", cost=4),
        ])
        self.assertEqual(min_attack_cost(root), 7)

    def test_feasibility_with_budget(self) -> None:
        root = AttackNode("breach", "and", cost=0, children=[
            AttackNode("a", "goal", cost=3),
            AttackNode("b", "goal", cost=4),
        ])
        self.assertTrue(is_attack_feasible(root, 7))
        self.assertFalse(is_attack_feasible(root, 6))

    def test_invalid_node(self) -> None:
        with self.assertRaises(ThreatModelError):
            AttackNode("x", "maybe")
        with self.assertRaises(ThreatModelError):
            AttackNode("x", "goal", cost=11)


if __name__ == "__main__":
    unittest.main()
