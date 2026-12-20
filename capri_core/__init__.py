"""Small, dependency-free Capri execution ledger and PromptSpec primitives."""

from .promptspec import (
    BriefParseResult,
    Compilation,
    CompilerProfile,
    Entity,
    EvidenceSpan,
    ExtractionCandidate,
    ExtractionProposal,
    PromptSpec,
    Reference,
    Relation,
    Requirement,
    UnresolvedLine,
    VisualCheck,
    VisualEvaluation,
    ValidationIssue,
    compile_prompt,
    evaluate_visual_checks,
    parse_brief,
    prompt_spec_from_dict,
    validate as validate_prompt_spec,
)
from .ledger import HashChainLedger, LedgerIntegrityError
from .health import HealthState, build_health_report
from .models import EvaluationRecord, EvidenceStage, EvaluatorType, Status
from .strategy import (
    StrategyEvaluation,
    StrategyEvaluationError,
    StrategyMetrics,
    StrategyObservation,
    evaluate_strategies,
    verify_strategy_evaluation,
)
from .strategy_promotion import (
    CohortPromotionResult,
    PromotionCohort,
    StrategyPromotionAssessment,
    StrategyPromotionError,
    assess_strategy_canary,
)
from .action_capsule import (
    ActionCapsule,
    ActionCapsuleError,
    CapsuleEvent,
    CapsuleIntegrityError,
    CapsuleState,
    create_action_capsule,
    transition_action_capsule,
    verify_action_capsule_history,
)

from .validation import RecordValidationError, contains_surrogate, validate_record

__all__ = [
    "BriefParseResult", "Compilation", "CompilerProfile", "Entity", "EvidenceSpan",
    "ExtractionCandidate", "ExtractionProposal", "PromptSpec", "Reference",
    "Relation", "Requirement", "UnresolvedLine", "ValidationIssue", "VisualCheck", "VisualEvaluation",
    "compile_prompt", "evaluate_visual_checks", "parse_brief",
    "prompt_spec_from_dict", "validate_prompt_spec",
    "EvaluationRecord", "EvidenceStage", "EvaluatorType", "Status",
    "RecordValidationError", "contains_surrogate", "validate_record", "HashChainLedger",
    "LedgerIntegrityError", "HealthState", "build_health_report",
    "StrategyEvaluation", "StrategyEvaluationError", "StrategyMetrics",
    "StrategyObservation", "evaluate_strategies", "verify_strategy_evaluation",
    "PromotionCohort", "CohortPromotionResult", "StrategyPromotionAssessment",
    "StrategyPromotionError", "assess_strategy_canary",
    "ActionCapsule", "ActionCapsuleError", "CapsuleEvent", "CapsuleIntegrityError",
    "CapsuleState", "create_action_capsule", "transition_action_capsule",
    "verify_action_capsule_history",
]
