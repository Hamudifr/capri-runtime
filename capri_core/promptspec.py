"""Deterministic, model-neutral PromptSpec intermediate representation and compiler.

This first implementation deliberately compiles structured briefs. It does not
pretend to parse arbitrary natural language or inspect generated pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence


_PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
_SECTIONS = frozenset({
    "identity", "composition", "pose", "relations", "style",
    "environment", "lighting", "constraints",
})


def _as_tuple(value: Any, field_name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be an ordered sequence, not text or an unordered iterable.")
    return tuple(value)


_DIRECTIONAL_RELATIONS = {
    "left_of", "right_of", "in_front_of", "behind", "above", "below",
}


@dataclass(frozen=True)
class Entity:
    id: str
    name: str
    attributes: Mapping[str, str] = field(default_factory=dict)
    source_span: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not isinstance(self.name, str):
            raise TypeError("Entity id and name must be strings.")
        if self.source_span is not None and not isinstance(self.source_span, str):
            raise TypeError("Entity source_span must be a string or None.")
        if not isinstance(self.attributes, Mapping):
            raise TypeError("Entity attributes must be a mapping.")
        attributes: dict[str, str] = {}
        for key, value in self.attributes.items():
            if not isinstance(key, str) or not key.strip():
                raise TypeError("Entity attribute names must be non-empty strings.")
            if not isinstance(value, str):
                raise TypeError("Entity attribute values must be strings.")
            attributes[key] = value
        object.__setattr__(
            self, "attributes", MappingProxyType(dict(sorted(attributes.items()))),
        )


@dataclass(frozen=True)
class Relation:
    id: str
    kind: str
    source: str
    target: str
    frame: str | None = None
    source_span: str | None = None

    def __post_init__(self) -> None:
        for name in ("id", "kind", "source", "target"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"Relation {name} must be a string.")
        if self.frame is not None and not isinstance(self.frame, str):
            raise TypeError("Relation frame must be a string or None.")
        if self.source_span is not None and not isinstance(self.source_span, str):
            raise TypeError("Relation source_span must be a string or None.")


@dataclass(frozen=True)
class Requirement:
    id: str
    text: str
    priority: str = "P1"
    owner: str | None = None
    category: str = "detail"
    source_span: str | None = None
    requires_visible: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("id", "text", "priority", "category"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"Requirement {name} must be a string.")
        if self.owner is not None and not isinstance(self.owner, str):
            raise TypeError("Requirement owner must be a string or None.")
        if self.source_span is not None and not isinstance(self.source_span, str):
            raise TypeError("Requirement source_span must be a string or None.")
        visible = _as_tuple(self.requires_visible, "requires_visible")
        if any(not isinstance(item, str) for item in visible):
            raise TypeError("requires_visible entries must be strings.")
        object.__setattr__(self, "requires_visible", visible)


@dataclass(frozen=True)
class Reference:
    id: str
    role: str
    description: str = ""
    source_span: str | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (self.id, self.role, self.description)):
            raise TypeError("Reference id, role and description must be strings.")
        if self.source_span is not None and not isinstance(self.source_span, str):
            raise TypeError("Reference source_span must be a string or None.")


@dataclass(frozen=True)
class EvidenceSpan:
    """Exact source evidence for one proposed extraction claim."""
    start: int
    end: int
    quote: str

    def __post_init__(self) -> None:
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("EvidenceSpan start must be an integer offset.")
        if isinstance(self.end, bool) or not isinstance(self.end, int):
            raise TypeError("EvidenceSpan end must be an integer offset.")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("EvidenceSpan offsets must satisfy 0 <= start < end.")
        if not isinstance(self.quote, str) or not self.quote:
            raise TypeError("EvidenceSpan quote must be non-empty text.")


@dataclass(frozen=True)
class ExtractionCandidate:
    """Untrusted proposal from an extraction model; never a canonical fact."""
    id: str
    record_kind: str
    record_id: str
    evidence: tuple[EvidenceSpan, ...]
    confidence: float | None = None
    ambiguities: tuple[str, ...] = ()
    decision: str = "proposed"

    def __post_init__(self) -> None:
        for name in ("id", "record_kind", "record_id", "decision"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f"ExtractionCandidate {name} must be non-empty text.")
        if self.record_kind not in {"entity", "relation", "requirement", "reference"}:
            raise ValueError("Unsupported extraction candidate record_kind.")
        if self.decision not in {"proposed", "accepted", "rejected"}:
            raise ValueError("decision must be proposed, accepted or rejected.")
        evidence = _as_tuple(self.evidence, "evidence")
        if not evidence or any(not isinstance(item, EvidenceSpan) for item in evidence):
            raise ValueError("Every extraction candidate needs at least one EvidenceSpan.")
        object.__setattr__(self, "evidence", evidence)
        ambiguities = _as_tuple(self.ambiguities, "ambiguities")
        if any(not isinstance(item, str) or not item.strip() for item in ambiguities):
            raise TypeError("ambiguities must contain non-empty strings.")
        object.__setattr__(self, "ambiguities", ambiguities)
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise TypeError("confidence must be a number or None.")
            if not 0.0 <= float(self.confidence) <= 1.0:
                raise ValueError("confidence must be between 0 and 1.")
            object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True)
class ExtractionProposal:
    """Evidence-grounded candidate set. Acceptance is an explicit review decision."""
    source_text: str
    candidates: tuple[ExtractionCandidate, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.source_text, str) or not self.source_text.strip():
            raise ValueError("ExtractionProposal requires the original source brief.")
        candidates = _as_tuple(self.candidates, "candidates")
        if any(not isinstance(item, ExtractionCandidate) for item in candidates):
            raise TypeError("candidates must contain ExtractionCandidate records.")
        ids = [item.id for item in candidates]
        if _duplicates(ids):
            raise ValueError("Extraction candidate IDs must be unique.")
        for candidate in candidates:
            for span in candidate.evidence:
                if span.end > len(self.source_text):
                    raise ValueError(f"Evidence span for {candidate.id} exceeds source text.")
                if self.source_text[span.start:span.end] != span.quote:
                    raise ValueError(f"Evidence quote for {candidate.id} does not match exact source offsets.")
        object.__setattr__(self, "candidates", candidates)

    @property
    def accepted(self) -> tuple[ExtractionCandidate, ...]:
        """Return explicitly accepted proposals; this does not promote them to PromptSpec."""
        return tuple(item for item in self.candidates if item.decision == "accepted")

    @property
    def unresolved(self) -> tuple[ExtractionCandidate, ...]:
        return tuple(item for item in self.candidates if item.decision == "proposed")


@dataclass(frozen=True)
class PromptSpec:
    entities: tuple[Entity, ...] = ()
    relations: tuple[Relation, ...] = ()
    requirements: tuple[Requirement, ...] = ()
    references: tuple[Reference, ...] = ()
    shot_size: str | None = None
    crop_includes: tuple[str, ...] = ()
    crop_excludes: tuple[str, ...] = ()
    style_modes: tuple[str, ...] = ()
    allow_hybrid_style: bool = False
    environment: str | None = None
    lighting: str | None = None

    def __post_init__(self) -> None:
        expected = {
            "entities": Entity, "relations": Relation,
            "requirements": Requirement, "references": Reference,
        }
        for name, item_type in expected.items():
            values = _as_tuple(getattr(self, name), name)
            if any(not isinstance(item, item_type) for item in values):
                raise TypeError(f"{name} must contain only {item_type.__name__} records.")
            object.__setattr__(self, name, values)
        for name in ("crop_includes", "crop_excludes", "style_modes"):
            values = _as_tuple(getattr(self, name), name)
            if any(not isinstance(item, str) for item in values):
                raise TypeError(f"{name} entries must be strings.")
            object.__setattr__(self, name, values)
        if not isinstance(self.allow_hybrid_style, bool):
            raise TypeError("allow_hybrid_style must be a boolean.")
        for name in ("shot_size", "environment", "lighting"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string or None.")


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    severity: str
    message: str
    affected_ids: tuple[str, ...] = ()
    proposed_repair: str | None = None
    changes_intent: bool = False


@dataclass(frozen=True)
class Compilation:
    text: str
    issues: tuple[ValidationIssue, ...]
    requirement_order: tuple[str, ...]
    profile_name: str
    profile_evidence_status: str


@dataclass(frozen=True)
class CompilerProfile:
    """Presentation profile only; no undocumented generator behavior is assumed."""
    name: str = "model-neutral"
    section_order: tuple[str, ...] = (
        "identity", "composition", "pose", "relations", "style",
        "environment", "lighting", "constraints",
    )
    evidence_status: str = "unknown"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not isinstance(self.evidence_status, str):
            raise TypeError("Compiler profile name and evidence status must be strings.")
        order = _as_tuple(self.section_order, "section_order")
        if any(not isinstance(item, str) or item not in _SECTIONS for item in order):
            raise ValueError(f"section_order entries must be known sections: {sorted(_SECTIONS)}")
        if len(set(order)) != len(order):
            raise ValueError("section_order cannot contain duplicate sections.")
        object.__setattr__(self, "section_order", order)


def _duplicates(values: Sequence[str]) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates


def validate(spec: PromptSpec) -> tuple[ValidationIssue, ...]:
    """Return deterministic diagnostics; never silently rewrite semantic intent."""
    issues: list[ValidationIssue] = []
    entity_ids = [item.id for item in spec.entities]
    requirement_ids = [item.id for item in spec.requirements]
    relation_ids = [item.id for item in spec.relations]
    reference_ids = [item.id for item in spec.references]

    for label, values in (
        ("entity", entity_ids),
        ("requirement", requirement_ids),
        ("relation", relation_ids),
        ("reference", reference_ids),
    ):
        for duplicate in sorted(_duplicates(values)):
            issues.append(ValidationIssue(
                code=f"duplicate_{label}_id",
                severity="error",
                message=f"Duplicate {label} identifier: {duplicate}",
                affected_ids=(duplicate,),
            ))

    known_entities = set(entity_ids)
    for entity in spec.entities:
        if not isinstance(entity.id, str) or not entity.id.strip() or not isinstance(entity.name, str) or not entity.name.strip():
            issues.append(ValidationIssue(
                code="empty_entity_identity",
                severity="error",
                message="Every entity needs a non-empty ID and name.",
                affected_ids=(entity.id,),
            ))

    for requirement in spec.requirements:
        if not isinstance(requirement.id, str) or not requirement.id.strip():
            issues.append(ValidationIssue(
                code="empty_requirement_id", severity="error",
                message="Every requirement needs a non-empty string ID.",
                affected_ids=(str(requirement.id),),
            ))
        if not isinstance(requirement.text, str) or not requirement.text.strip():
            issues.append(ValidationIssue(
                code="empty_requirement", severity="error",
                message=f"Requirement {requirement.id} has no valid instruction text.",
                affected_ids=(str(requirement.id),),
            ))
        if not isinstance(requirement.category, str) or not requirement.category.strip():
            issues.append(ValidationIssue(
                code="invalid_requirement_category", severity="error",
                message=f"Requirement {requirement.id} needs a non-empty category.",
                affected_ids=(str(requirement.id),),
            ))
        if requirement.priority not in _PRIORITY_ORDER:
            issues.append(ValidationIssue(
                code="unknown_priority",
                severity="error",
                message=f"Unknown priority {requirement.priority!r}; use P0, P1, P2 or P3.",
                affected_ids=(requirement.id,),
            ))
        if requirement.owner is not None and requirement.owner not in known_entities:
            issues.append(ValidationIssue(
                code="unknown_requirement_owner",
                severity="error",
                message=f"Requirement {requirement.id} refers to missing entity {requirement.owner}.",
                affected_ids=(requirement.id, requirement.owner),
                proposed_repair="Attach the requirement to an existing entity or mark it scene-level.",
                changes_intent=True,
            ))
        excluded = {item.strip().casefold() for item in spec.crop_excludes}
        hidden = excluded.intersection(
            item.strip().casefold() for item in requirement.requires_visible
        )
        if hidden:
            issues.append(ValidationIssue(
                code="required_detail_outside_crop",
                severity="error",
                message=(
                    f"Requirement {requirement.id} needs {', '.join(sorted(hidden))}, "
                    "but the crop excludes it."
                ),
                affected_ids=(requirement.id,),
                proposed_repair="Change the crop or remove the visibility requirement.",
                changes_intent=True,
            ))
        if any(not isinstance(item, str) or not item.strip() for item in requirement.requires_visible):
            issues.append(ValidationIssue(
                code="invalid_visibility_target", severity="error",
                message=f"Requirement {requirement.id} has an invalid visibility target.",
                affected_ids=(str(requirement.id),),
            ))

    for relation in spec.relations:
        if not isinstance(relation.id, str) or not relation.id.strip() or not isinstance(relation.kind, str) or not relation.kind.strip():
            issues.append(ValidationIssue(
                code="invalid_relation_identity", severity="error",
                message="Every relation needs a non-empty string ID and kind.",
                affected_ids=(str(relation.id),),
            ))
        missing = [item for item in (relation.source, relation.target) if item not in known_entities]
        if missing:
            issues.append(ValidationIssue(
                code="dangling_relation",
                severity="error",
                message=f"Relation {relation.id} refers to unknown entities: {', '.join(missing)}.",
                affected_ids=(relation.id, *missing),
            ))
        if relation.frame is not None and (not isinstance(relation.frame, str) or not relation.frame.strip()):
            issues.append(ValidationIssue(
                code="invalid_coordinate_frame", severity="error",
                message=f"Relation {relation.id} has an empty or invalid coordinate frame.",
                affected_ids=(str(relation.id),),
            ))
        if relation.source == relation.target:
            issues.append(ValidationIssue(
                code="self_relation", severity="error",
                message=f"Relation {relation.id} connects an entity to itself.",
                affected_ids=(relation.id, relation.source),
            ))
        if relation.kind in _DIRECTIONAL_RELATIONS and not relation.frame:
            issues.append(ValidationIssue(
                code="missing_coordinate_frame",
                severity="warning",
                message=f"Directional relation {relation.id} has no camera/scene coordinate frame.",
                affected_ids=(relation.id,),
                proposed_repair="Specify 'camera' or 'scene' (or another explicitly defined frame).",
                changes_intent=False,
            ))

    if not spec.allow_hybrid_style and len(set(spec.style_modes)) > 1:
        issues.append(ValidationIssue(
            code="ambiguous_style_mix",
            severity="warning",
            message=(
                "Multiple rendering modes are specified without an explicit hybrid-style decision: "
                + ", ".join(spec.style_modes)
            ),
            proposed_repair="Choose one rendering mode or explicitly allow a deliberate hybrid.",
            changes_intent=True,
        ))

    for reference in spec.references:
        if not isinstance(reference.id, str) or not reference.id.strip() or not isinstance(reference.role, str) or not reference.role.strip():
            issues.append(ValidationIssue(
                code="invalid_reference_identity", severity="error",
                message="Every reference needs a non-empty string ID and role.",
                affected_ids=(str(reference.id),),
            ))
            continue
        if reference.role.strip().lower() not in {
            "identity", "face", "costume", "pose", "composition",
            "palette", "material", "environment",
        }:
            issues.append(ValidationIssue(
                code="unknown_reference_role",
                severity="warning",
                message=f"Reference {reference.id} has an unrecognized role {reference.role!r}.",
                affected_ids=(reference.id,),
            ))

    return tuple(issues)


def _ordered_requirements(spec: PromptSpec) -> list[Requirement]:
    return sorted(
        spec.requirements,
        key=lambda item: (
            _PRIORITY_ORDER.get(item.priority, 99),
            item.category,
            item.id,
        ),
    )


def compile_prompt(
    spec: PromptSpec,
    profile: CompilerProfile | None = None,
    *,
    strict: bool = True,
) -> Compilation:
    """Compile a structured PromptSpec to readable instructions.

    In strict mode, any error-severity diagnostic prevents compilation.
    Warnings remain visible in the returned result.
    """
    selected_profile = profile or CompilerProfile()
    issues = validate(spec)
    errors = [item for item in issues if item.severity == "error"]
    if strict and errors:
        summary = "; ".join(f"{item.code}: {item.message}" for item in errors)
        raise ValueError(f"PromptSpec validation failed: {summary}")

    entities = {item.id: item for item in spec.entities}
    requirements = _ordered_requirements(spec)
    sections: dict[str, list[str]] = {
        "identity": [],
        "composition": [],
        "pose": [],
        "relations": [],
        "style": [],
        "environment": [],
        "lighting": [],
        "constraints": [],
    }

    for entity in spec.entities:
        attributes = "; ".join(
            f"{key}: {value}" for key, value in sorted(entity.attributes.items())
        )
        line = f"{entity.name} [entity {entity.id}]"
        if attributes:
            line += f" — {attributes}"
        sections["identity"].append(line)

    if spec.shot_size:
        sections["composition"].append(f"Shot size: {spec.shot_size}.")
    if spec.crop_includes:
        sections["composition"].append(
            "Keep visible: " + ", ".join(spec.crop_includes) + "."
        )
    if spec.crop_excludes:
        sections["composition"].append(
            "Keep outside the frame: " + ", ".join(spec.crop_excludes) + "."
        )

    priority_lines: list[str] = []
    for requirement in requirements:
        owner = entities.get(requirement.owner) if requirement.owner else None
        prefix = f"{owner.name}: " if owner else ""
        priority_lines.append(
            f"[{requirement.priority} | {requirement.category} | {requirement.id}] "
            f"{prefix}{requirement.text}"
        )

    for relation in spec.relations:
        source = entities.get(relation.source)
        target = entities.get(relation.target)
        if source and target:
            frame = f" in {relation.frame} coordinates" if relation.frame else ""
            sections["relations"].append(
                f"{source.name} {relation.kind.replace('_', ' ')} {target.name}{frame}."
            )

    if spec.style_modes:
        sections["style"].insert(0, "Rendering mode: " + ", ".join(spec.style_modes) + ".")
    if spec.environment:
        sections["environment"].append(spec.environment)
    if spec.lighting:
        sections["lighting"].append(spec.lighting)
    if spec.references:
        sections["constraints"].append(
            "Reference roles: " + "; ".join(
                f"{item.id} = {item.role}" +
                (f" ({item.description})" if item.description else "")
                for item in spec.references
            ) + "."
        )

    lines: list[str] = []
    if priority_lines:
        lines.append("PRIORITY REQUIREMENTS")
        lines.extend(f"- {item}" for item in priority_lines)
    for section_name in selected_profile.section_order:
        content = sections.get(section_name, [])
        if content:
            lines.append(section_name.upper())
            lines.extend(f"- {item}" for item in content)

    return Compilation(
        text="\n".join(lines),
        issues=issues,
        requirement_order=tuple(item.id for item in requirements),
        profile_name=selected_profile.name,
        profile_evidence_status=selected_profile.evidence_status,
    )


def prompt_spec_from_dict(payload: Mapping[str, Any]) -> PromptSpec:
    """Load a JSON-compatible mapping with explicit, predictable field names."""
    if not isinstance(payload, Mapping):
        raise TypeError("PromptSpec payload must be a mapping.")
    hybrid = payload.get("allow_hybrid_style", False)
    if not isinstance(hybrid, bool):
        raise TypeError("allow_hybrid_style must be a boolean.")
    try:
        return PromptSpec(
            entities=tuple(Entity(**item) for item in payload.get("entities", ())),
            relations=tuple(Relation(**item) for item in payload.get("relations", ())),
            requirements=tuple(Requirement(**item) for item in payload.get("requirements", ())),
            references=tuple(Reference(**item) for item in payload.get("references", ())),
            shot_size=payload.get("shot_size"),
            crop_includes=payload.get("crop_includes", ()),
            crop_excludes=payload.get("crop_excludes", ()),
            style_modes=payload.get("style_modes", ()),
            allow_hybrid_style=payload.get("allow_hybrid_style", False),
            environment=payload.get("environment"),
            lighting=payload.get("lighting"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid PromptSpec payload: {exc}") from exc


@dataclass(frozen=True)
class UnresolvedLine:
    """A source line the constrained parser refused to interpret."""
    line_number: int
    text: str
    reason: str


@dataclass(frozen=True)
class BriefParseResult:
    spec: PromptSpec
    unresolved: tuple[UnresolvedLine, ...]


def _parse_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in text.split("|"):
        key, separator, value = part.partition("=")
        key = key.strip()
        value = value.strip()
        if not separator or not key or not value:
            raise ValueError(f"Expected non-empty key=value field, got {part!r}.")
        if key in fields:
            raise ValueError(f"Duplicate field {key!r}.")
        fields[key] = value
    return fields


def parse_brief(text: str) -> BriefParseResult:
    """Parse PromptSpec's explicit line grammar without guessing at free prose.

    Supported forms:
      entity: id=lead | name=Mira | hair=violet | coat=black
      relation: id=r1 | source=lead | kind=left_of | target=friend | frame=camera
      requirement: id=face | text=Preserve the reference face | priority=P0 | owner=lead
      reference: id=ref1 | role=identity | description=front portrait
      shot_size: full body
      include: feet, ground contact
      exclude: background text
      style: cel-shaded anime
      environment: rainy Tokyo street
      lighting: cool rim light and warm key light
      allow_hybrid_style: false

    Unknown or malformed lines are returned verbatim as unresolved; they are
    never silently converted into invented entities or requirements.
    """
    if not isinstance(text, str):
        raise TypeError("Brief text must be a string.")

    entities: list[Entity] = []
    relations: list[Relation] = []
    requirements: list[Requirement] = []
    references: list[Reference] = []
    include: list[str] = []
    exclude: list[str] = []
    styles: list[str] = []
    unresolved: list[UnresolvedLine] = []
    singletons: dict[str, str] = {}
    hybrid = False
    hybrid_line_number = 0

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if line.startswith("entity:"):
                fields = _parse_fields(line[len("entity:"):].strip())
                entity_id = fields.pop("id")
                name = fields.pop("name")
                entities.append(Entity(entity_id, name, fields, source_span=f"line:{line_number}"))
            elif line.startswith("relation:"):
                fields = _parse_fields(line[len("relation:"):].strip())
                fields.setdefault("source_span", f"line:{line_number}")
                relations.append(Relation(**fields))
            elif line.startswith("requirement:"):
                fields = _parse_fields(line[len("requirement:"):].strip())
                if "visible" in fields:
                    fields["requires_visible"] = tuple(
                        item.strip() for item in fields.pop("visible").split(",") if item.strip()
                    )
                fields.setdefault("source_span", f"line:{line_number}")
                requirements.append(Requirement(**fields))
            elif line.startswith("reference:"):
                fields = _parse_fields(line[len("reference:"):].strip())
                fields.setdefault("source_span", f"line:{line_number}")
                references.append(Reference(**fields))
            elif ":" in line:
                key, value = line.split(":", 1)
                key, value = key.strip(), value.strip()
                if not value:
                    raise ValueError("Directive value is empty.")
                if key in {"shot_size", "environment", "lighting", "allow_hybrid_style"}:
                    if key in singletons:
                        raise ValueError(f"Duplicate singleton directive {key!r}.")
                    singletons[key] = value
                    if key == "allow_hybrid_style":
                        hybrid_line_number = line_number
                elif key == "include":
                    include.extend(item.strip() for item in value.split(",") if item.strip())
                elif key == "exclude":
                    exclude.extend(item.strip() for item in value.split(",") if item.strip())
                elif key == "style":
                    styles.append(value)
                else:
                    raise ValueError(f"Unknown directive {key!r}.")
            else:
                raise ValueError("Line does not match a supported PromptSpec directive.")
        except (KeyError, TypeError, ValueError) as exc:
            unresolved.append(UnresolvedLine(line_number, raw_line, str(exc)))

    raw_hybrid = singletons.get("allow_hybrid_style", "false").lower()
    if raw_hybrid not in {"true", "false"}:
        unresolved.append(UnresolvedLine(
            hybrid_line_number, f"allow_hybrid_style: {singletons['allow_hybrid_style']}",
            "Expected true or false.",
        ))
    else:
        hybrid = raw_hybrid == "true"

    spec = PromptSpec(
        entities=tuple(entities),
        relations=tuple(relations),
        requirements=tuple(requirements),
        references=tuple(references),
        shot_size=singletons.get("shot_size"),
        crop_includes=tuple(include),
        crop_excludes=tuple(exclude),
        style_modes=tuple(styles),
        allow_hybrid_style=hybrid,
        environment=singletons.get("environment"),
        lighting=singletons.get("lighting"),
    )
    return BriefParseResult(spec=spec, unresolved=tuple(unresolved))


_VISUAL_STATUSES = frozenset({"pass", "partial", "fail", "unobservable"})


@dataclass(frozen=True)
class VisualCheck:
    """A human-observed result for one requirement; never an AI pixel claim."""
    requirement_id: str
    status: str
    evidence: str
    note: str = ""

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) for value in (
            self.requirement_id, self.status, self.evidence, self.note,
        )):
            raise TypeError("VisualCheck fields must be strings.")
        if self.status not in _VISUAL_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VISUAL_STATUSES)}.")
        if not self.requirement_id.strip() or not self.evidence.strip():
            raise ValueError("VisualCheck requires a requirement ID and observable evidence or reason.")


@dataclass(frozen=True)
class VisualEvaluation:
    checks: tuple[VisualCheck, ...]
    missing_requirement_ids: tuple[str, ...]
    unknown_requirement_ids: tuple[str, ...]
    duplicate_requirement_ids: tuple[str, ...]
    counts: Mapping[str, int]
    p0_failures: tuple[str, ...]
    complete: bool
    all_pass: bool


def evaluate_visual_checks(
    spec: PromptSpec,
    checks: Sequence[VisualCheck],
) -> VisualEvaluation:
    """Validate human-authored visual observations against the original brief.

    This function does not receive or inspect pixels. It only audits whether
    each requirement has one explicit human observation and summarizes it.
    """
    if not isinstance(spec, PromptSpec):
        raise TypeError("spec must be a PromptSpec.")
    spec_errors = [item for item in validate(spec) if item.severity == "error"]
    if spec_errors:
        raise ValueError(
            "Cannot evaluate an invalid PromptSpec: "
            + "; ".join(item.code for item in spec_errors)
        )
    normalized_checks = _as_tuple(checks, "checks")
    if any(not isinstance(item, VisualCheck) for item in normalized_checks):
        raise TypeError("checks must contain only VisualCheck records.")

    requirement_ids = [item.id for item in spec.requirements]
    expected = set(requirement_ids)
    observed = [item.requirement_id for item in normalized_checks]
    observed_set = set(observed)
    duplicates = tuple(sorted(_duplicates(observed)))
    missing = tuple(sorted(expected - observed_set))
    unknown = tuple(sorted(observed_set - expected))
    counts = {
        status: sum(item.status == status for item in normalized_checks)
        for status in sorted(_VISUAL_STATUSES)
    }
    priority_by_id = {item.id: item.priority for item in spec.requirements}
    p0_failures = tuple(sorted(
        set(missing).intersection(
            item.id for item in spec.requirements if item.priority == "P0"
        )
        | {
            item.requirement_id for item in normalized_checks
            if priority_by_id.get(item.requirement_id) == "P0"
            and item.status in {"partial", "fail", "unobservable"}
        }
    ))
    complete = not missing and not unknown and not duplicates
    all_pass = complete and all(item.status == "pass" for item in normalized_checks)
    return VisualEvaluation(
        checks=normalized_checks,
        missing_requirement_ids=missing,
        unknown_requirement_ids=unknown,
        duplicate_requirement_ids=duplicates,
        counts=MappingProxyType(counts),
        p0_failures=p0_failures,
        complete=complete,
        all_pass=all_pass,
    )
