"""Threat modeling fundamentals (S39): STRIDE, assets, attack trees.

A dependency-free reference model of the security-analysis layer, encoded as
tested primitives. Pure data + scoring (stdlib only) so it can be trained
against offline and reused by the defense layers above it.

Covers:
- The STRIDE threat-classification model (Spoofing, Tampering, Repudiation,
  Information disclosure, Denial of service, Elevation of privilege)
- Asset inventory with sensitivity scoring
- Threat records with likelihood/impact/priority scoring
- Attack trees (AND/OR nodes) and minimum-cost attack-path evaluation
- Data-flow trust-boundary modeling
"""

from __future__ import annotations

from dataclasses import dataclass, field


class ThreatModelError(ValueError):
    """Raised for invalid threat-model structures."""


# ---------------------------------------------------------------------------
# STRIDE
# ---------------------------------------------------------------------------

STRIDE_CATEGORIES: dict[str, str] = {
    "Spoofing": "an attacker pretends to be a trusted identity",
    "Tampering": "an attacker modifies data or code in transit or at rest",
    "Repudiation": "an actor denies an action with no way to prove it happened",
    "Information disclosure": "data leaks to an unauthorized party",
    "Denial of service": "an attacker makes a service unavailable",
    "Elevation of privilege": "an attacker gains higher rights than intended",
}


def stride_category(name: str) -> str:
    """The STRIDE category description for a name."""
    try:
        return STRIDE_CATEGORIES[name]
    except KeyError:
        raise ThreatModelError(f"unknown STRIDE category: {name!r}") from None


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------

# Asset sensitivity levels and their numeric weight.
SENSITIVITY_WEIGHTS: dict[str, int] = {
    "public": 1,
    "internal": 2,
    "confidential": 3,
    "restricted": 4,
}


@dataclass(frozen=True)
class Asset:
    """A security-relevant asset: data, service, host or identity."""

    name: str
    kind: str  # data | service | host | identity | key
    sensitivity: str = "internal"

    def __post_init__(self) -> None:
        if self.sensitivity not in SENSITIVITY_WEIGHTS:
            raise ThreatModelError(f"unknown sensitivity: {self.sensitivity!r}")

    @property
    def weight(self) -> int:
        return SENSITIVITY_WEIGHTS[self.sensitivity]


# ---------------------------------------------------------------------------
# Threats
# ---------------------------------------------------------------------------

@dataclass
class Threat:
    """A recorded threat against an asset, scored for prioritization."""

    name: str
    category: str  # STRIDE category
    asset: str
    likelihood: int = 1  # 0 (improbable) .. 3 (likely)
    impact: int = 1      # 0 (negligible) .. 3 (severe)
    description: str = ""
    mitigations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.category not in STRIDE_CATEGORIES:
            raise ThreatModelError(f"unknown STRIDE category: {self.category!r}")
        if not 0 <= self.likelihood <= 3:
            raise ThreatModelError(f"likelihood out of range: {self.likelihood}")
        if not 0 <= self.impact <= 3:
            raise ThreatModelError(f"impact out of range: {self.impact}")

    @property
    def priority(self) -> int:
        """Priority score 0..9 (likelihood × impact). Higher = handle first."""
        return self.likelihood * self.impact


# ---------------------------------------------------------------------------
# Trust boundaries and data flows
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrustBoundary:
    """A boundary where trust level changes (e.g. user input -> trusted code)."""

    name: str
    description: str = ""


@dataclass(frozen=True)
class DataFlow:
    """A data flow across (or within) trust boundaries."""

    name: str
    source: str
    destination: str
    crosses_boundary: bool = False


# ---------------------------------------------------------------------------
# Threat model
# ---------------------------------------------------------------------------

@dataclass
class ThreatModel:
    """A complete threat model: assets, boundaries, flows and threats."""

    name: str
    assets: dict[str, Asset] = field(default_factory=dict)
    boundaries: dict[str, TrustBoundary] = field(default_factory=dict)
    flows: dict[str, DataFlow] = field(default_factory=dict)
    threats: dict[str, Threat] = field(default_factory=dict)

    # -- construction ------------------------------------------------------

    def add_asset(self, asset: Asset) -> None:
        if asset.name in self.assets:
            raise ThreatModelError(f"asset already exists: {asset.name!r}")
        self.assets[asset.name] = asset

    def add_boundary(self, boundary: TrustBoundary) -> None:
        if boundary.name in self.boundaries:
            raise ThreatModelError(f"boundary already exists: {boundary.name!r}")
        self.boundaries[boundary.name] = boundary

    def add_flow(self, flow: DataFlow) -> None:
        if flow.name in self.flows:
            raise ThreatModelError(f"flow already exists: {flow.name!r}")
        if flow.source not in self.assets:
            raise ThreatModelError(f"unknown source asset: {flow.source!r}")
        if flow.destination not in self.assets:
            raise ThreatModelError(f"unknown destination asset: {flow.destination!r}")
        self.flows[flow.name] = flow

    def add_threat(self, threat: Threat) -> None:
        if threat.asset not in self.assets:
            raise ThreatModelError(f"unknown asset: {threat.asset!r}")
        if threat.name in self.threats:
            raise ThreatModelError(f"threat already exists: {threat.name!r}")
        self.threats[threat.name] = threat

    # -- analysis ---------------------------------------------------------

    def unprotected_flows(self) -> list[str]:
        """Flows that cross a trust boundary with no recorded threat.

        Every boundary-crossing flow should have at least one associated
        threat; this returns the ones that were missed (defense-in-depth gap).
        """
        threatened_assets = {t.asset for t in self.threats.values()}
        return [
            flow.name for flow in self.flows.values()
            if flow.crosses_boundary and flow.destination not in threatened_assets
        ]

    def risks_by_priority(self) -> list[Threat]:
        """All threats sorted by priority (desc), then likelihood, then name."""
        return sorted(
            self.threats.values(),
            key=lambda t: (-t.priority, -t.likelihood, t.name),
        )

    def highest_risk(self) -> Threat | None:
        """The single highest-priority threat, or ``None`` if none recorded."""
        ordered = self.risks_by_priority()
        return ordered[0] if ordered else None

    def summary(self) -> str:
        """A one-line human-readable summary of the model's risk posture."""
        total = len(self.threats)
        if total == 0:
            return f"{self.name}: no threats recorded"
        top = self.highest_risk()
        return (
            f"{self.name}: {total} threat(s); highest risk "
            f"{top.name} ({top.category}) priority {top.priority}"
        )


# ---------------------------------------------------------------------------
# Attack trees
# ---------------------------------------------------------------------------

@dataclass
class AttackNode:
    """A node in an attack tree.

    ``kind`` is "goal" (root), "or" (any child succeeds) or "and" (all
    children must succeed). ``cost`` is an effort estimate 0..10; composite
    nodes may use 0 (a pure combinator with no added cost).
    """

    name: str
    kind: str = "goal"
    cost: int = 1
    children: list["AttackNode"] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in ("goal", "or", "and"):
            raise ThreatModelError(f"unknown attack-node kind: {self.kind!r}")
        if not 0 <= self.cost <= 10:
            raise ThreatModelError(f"attack cost out of range: {self.cost}")


def min_attack_cost(node: AttackNode) -> int:
    """The minimum total cost to achieve the root goal.

    - "or": the cheapest child path
    - "and": the sum of all child costs (all required)
    - "goal" with no children: its own cost
    """
    if node.kind == "goal" and not node.children:
        return node.cost
    if node.kind == "or":
        return min(min_attack_cost(child) for child in node.children)
    return node.cost + sum(min_attack_cost(child) for child in node.children)


def is_attack_feasible(node: AttackNode, budget: int) -> bool:
    """True if the root goal can be achieved within ``budget`` effort."""
    return min_attack_cost(node) <= budget
