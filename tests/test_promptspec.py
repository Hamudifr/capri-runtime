"""Tests for the deterministic PromptSpec compiler."""
import unittest

from capri_core.promptspec import (
    CompilerProfile,
    EvidenceSpan,
    ExtractionCandidate,
    ExtractionProposal,
    Entity,
    PromptSpec,
    Relation,
    Reference,
    Requirement,
    VisualCheck,
    evaluate_visual_checks,
    compile_prompt,
    parse_brief,
    prompt_spec_from_dict,
    validate,
)


class ExtractionProposalTests(unittest.TestCase):
    def test_exact_source_evidence_is_required(self):
        source = "A woman with violet hair stands beside a red car."
        candidate = ExtractionCandidate(
            "c1", "entity", "person",
            (EvidenceSpan(0, 7, "A woman"),),
        )
        proposal = ExtractionProposal(source, (candidate,))
        self.assertEqual(proposal.unresolved, (candidate,))
        self.assertEqual(proposal.accepted, ())

    def test_rejects_quote_that_does_not_match_source_offsets(self):
        with self.assertRaises(ValueError):
            ExtractionProposal("violet hair", (
                ExtractionCandidate(
                    "c1", "entity", "person",
                    (EvidenceSpan(0, 6, "red hair"),),
                ),
            ))

    def test_rejects_out_of_range_evidence(self):
        with self.assertRaises(ValueError):
            ExtractionProposal("cat", (
                ExtractionCandidate(
                    "c1", "entity", "cat",
                    (EvidenceSpan(0, 5, "cat!!"),),
                ),
            ))

    def test_candidate_confidence_is_bounded_and_not_required(self):
        candidate = ExtractionCandidate(
            "c1", "requirement", "r1",
            (EvidenceSpan(0, 3, "cat"),),
        )
        self.assertIsNone(candidate.confidence)
        with self.assertRaises(ValueError):
            ExtractionCandidate(
                "c2", "requirement", "r1",
                (EvidenceSpan(0, 3, "cat"),), confidence=1.1,
            )

    def test_ambiguity_is_preserved_instead_of_resolved(self):
        candidate = ExtractionCandidate(
            "c1", "relation", "r1",
            (EvidenceSpan(0, 15, "person in black"),),
            ambiguities=("Does black describe clothing or another attribute?",),
        )
        self.assertTrue(candidate.ambiguities)

    def test_only_explicitly_accepted_candidates_are_returned(self):
        source = "A woman stands beside a red car."
        pending = ExtractionCandidate(
            "c1", "entity", "person", (EvidenceSpan(0, 7, "A woman"),)
        )
        accepted = ExtractionCandidate(
            "c2", "entity", "car", (EvidenceSpan(24, 31, "red car"),),
            decision="accepted",
        )
        proposal = ExtractionProposal(source, (pending, accepted))
        self.assertEqual(proposal.accepted, (accepted,))
        self.assertEqual(proposal.unresolved, (pending,))

    def test_rejects_duplicate_candidate_ids(self):
        source = "cat"
        first = ExtractionCandidate("same", "entity", "a", (EvidenceSpan(0, 3, "cat"),))
        second = ExtractionCandidate("same", "entity", "b", (EvidenceSpan(0, 3, "cat"),))
        with self.assertRaises(ValueError):
            ExtractionProposal(source, (first, second))

    def test_rejects_untyped_candidate_records(self):
        with self.assertRaises(TypeError):
            ExtractionProposal("cat", ("untrusted model output",))


class PromptSpecValidationTests(unittest.TestCase):
    def test_detects_missing_owner(self):
        issues = validate(PromptSpec(requirements=(
            Requirement("r1", "red jacket", owner="missing"),
        )))
        self.assertIn("unknown_requirement_owner", {item.code for item in issues})

    def test_detects_direction_without_frame(self):
        spec = PromptSpec(
            entities=(Entity("a", "A"), Entity("b", "B")),
            relations=(Relation("rel", "left_of", "a", "b"),),
        )
        issues = validate(spec)
        self.assertIn("missing_coordinate_frame", {item.code for item in issues})

    def test_detects_crop_contradiction(self):
        spec = PromptSpec(
            requirements=(
                Requirement("feet", "Show both feet", requires_visible=("feet",)),
            ),
            crop_excludes=("feet",),
        )
        issues = validate(spec)
        self.assertIn("required_detail_outside_crop", {item.code for item in issues})

    def test_detects_dangling_relation(self):
        spec = PromptSpec(relations=(Relation("r", "touching", "a", "b"),))
        self.assertIn("dangling_relation", {item.code for item in validate(spec)})

    def test_hybrid_must_be_explicit(self):
        spec = PromptSpec(style_modes=("PBR", "cel shading"))
        self.assertIn("ambiguous_style_mix", {item.code for item in validate(spec)})
        accepted = PromptSpec(
            style_modes=("PBR", "cel shading"),
            allow_hybrid_style=True,
        )
        self.assertNotIn("ambiguous_style_mix", {item.code for item in validate(accepted)})

    def test_strict_compile_rejects_errors(self):
        with self.assertRaises(ValueError):
            compile_prompt(PromptSpec(requirements=(
                Requirement("r", "attribute", owner="absent"),
            )))

    def test_non_strict_compile_keeps_diagnostics(self):
        result = compile_prompt(
            PromptSpec(requirements=(Requirement("r", "detail", owner="absent"),)),
            strict=False,
        )
        self.assertTrue(result.issues)
        self.assertIn("detail", result.text)

    def test_priority_order_is_stable(self):
        spec = PromptSpec(requirements=(
            Requirement("z", "optional", priority="P3"),
            Requirement("b", "identity", priority="P0"),
            Requirement("a", "pose", priority="P1"),
        ))
        result = compile_prompt(spec)
        self.assertEqual(result.requirement_order, ("b", "a", "z"))

    def test_global_priority_precedes_section_order(self):
        spec = PromptSpec(requirements=(
            Requirement("low", "optional style", priority="P3", category="style"),
            Requirement("critical", "preserve identity", priority="P0", category="identity"),
        ))
        output = compile_prompt(spec).text
        self.assertLess(output.index("critical"), output.index("low"))

    def test_entity_attributes_are_immutable(self):
        entity = Entity("e", "Mira", {"hair": "violet"})
        with self.assertRaises(TypeError):
            entity.attributes["hair"] = "blue"

    def test_attributes_are_bound_to_named_entity(self):
        spec = PromptSpec(entities=(
            Entity("e1", "Mira", {"hair": "violet", "coat": "black"}),
            Entity("e2", "Noah", {"hair": "white"}),
        ))
        output = compile_prompt(spec).text
        self.assertIn("Mira [entity e1] — coat: black; hair: violet", output)
        self.assertIn("Noah [entity e2] — hair: white", output)

    def test_dict_loader_normalizes_sequence_fields(self):
        spec = prompt_spec_from_dict({
            "entities": [{"id": "a", "name": "A"}],
            "requirements": [{
                "id": "r", "text": "show face", "requires_visible": ["face"],
            }],
            "crop_includes": ["head"],
        })
        self.assertEqual(spec.requirements[0].requires_visible, ("face",))
        self.assertEqual(spec.crop_includes, ("head",))

    def test_profile_is_labeled_and_not_claimed_as_model_fact(self):
        profile = CompilerProfile(name="local-test", evidence_status="assumed")
        result = compile_prompt(PromptSpec(), profile)
        self.assertEqual(result.profile_name, "local-test")
        self.assertEqual(result.profile_evidence_status, "assumed")

    def test_spec_normalizes_mutable_input_collections(self):
        entities = [Entity("a", "A")]
        spec = PromptSpec(entities=entities)
        entities.append(Entity("b", "B"))
        self.assertEqual(tuple(item.id for item in spec.entities), ("a",))


    def test_reference_ids_are_checked_for_duplicates(self):
        spec = PromptSpec(references=(
            Reference("ref", "identity"),
            Reference("ref", "pose"),
        ))
        self.assertIn("duplicate_reference_id", {item.code for item in validate(spec)})

    def test_requirement_visibility_input_is_immutable(self):
        visible = ["face", "hands"]
        requirement = Requirement("r", "show face and hands", requires_visible=visible)
        visible.append("feet")
        self.assertEqual(requirement.requires_visible, ("face", "hands"))

    def test_string_is_not_accepted_as_a_sequence_field(self):
        with self.assertRaises(TypeError):
            PromptSpec(style_modes="cel shading")

    def test_non_string_entity_attributes_are_rejected(self):
        with self.assertRaises(TypeError):
            Entity("e", "Mira", {"age": 20})

    def test_dict_loader_rejects_string_boolean_coercion(self):
        with self.assertRaises(TypeError):
            prompt_spec_from_dict({"allow_hybrid_style": "false"})

    def test_dict_loader_rejects_text_for_sequence_fields(self):
        with self.assertRaises(ValueError):
            prompt_spec_from_dict({"style_modes": "cel shading"})

    def test_compiler_profile_rejects_unknown_sections(self):
        with self.assertRaises(ValueError):
            CompilerProfile(section_order=("identity", "made_up"))

    def test_compiler_profile_normalizes_mutable_order(self):
        order = ["identity", "composition"]
        profile = CompilerProfile(section_order=order)
        order.append("lighting")
        self.assertEqual(profile.section_order, ("identity", "composition"))

    def test_prompt_spec_rejects_wrong_record_types(self):
        with self.assertRaises(TypeError):
            PromptSpec(entities=("not-an-entity",))

    def test_empty_requirement_identifier_is_reported(self):
        issues = validate(PromptSpec(requirements=(Requirement("", "show face"),)))
        self.assertIn("empty_requirement_id", {item.code for item in issues})


    def test_parser_extracts_explicit_entities_relations_and_requirements(self):
        result = parse_brief(
            "entity: id=lead | name=Mira | hair=violet\n"
            "entity: id=friend | name=Noah | hair=white\n"
            "relation: id=r1 | source=lead | kind=left_of | target=friend | frame=camera\n"
            "requirement: id=face | text=Preserve the reference face | priority=P0 | owner=lead | visible=face,eyes\n"
            "reference: id=ref1 | role=identity | description=front portrait\n"
            "shot_size: full body\n"
            "include: feet, ground contact\n"
            "style: cel-shaded anime"
        )
        self.assertEqual(len(result.spec.entities), 2)
        self.assertEqual(result.spec.entities[0].attributes["hair"], "violet")
        self.assertEqual(result.spec.entities[0].source_span, "line:1")
        self.assertEqual(result.spec.relations[0].frame, "camera")
        self.assertEqual(result.spec.relations[0].source_span, "line:3")
        self.assertEqual(result.spec.requirements[0].source_span, "line:4")
        self.assertEqual(result.spec.references[0].source_span, "line:5")
        self.assertEqual(result.spec.requirements[0].requires_visible, ("face", "eyes"))
        self.assertEqual(result.spec.shot_size, "full body")
        self.assertEqual(result.unresolved, ())

    def test_parser_preserves_unrecognized_prose_instead_of_guessing(self):
        line = "A mysterious figure watches the city from above."
        result = parse_brief(line)
        self.assertEqual(result.spec.entities, ())
        self.assertEqual(len(result.unresolved), 1)
        self.assertEqual(result.unresolved[0].text, line)
        self.assertEqual(result.unresolved[0].line_number, 1)

    def test_parser_reports_malformed_directives_with_source_line(self):
        result = parse_brief(
            "entity: id=lead | name=Mira\n"
            "requirement: id=face | priority=P0"
        )
        self.assertEqual(len(result.spec.entities), 1)
        self.assertEqual(result.unresolved[0].line_number, 2)

    def test_parser_does_not_silently_overwrite_duplicate_singletons(self):
        result = parse_brief("shot_size: portrait\nshot_size: full body")
        self.assertEqual(result.spec.shot_size, "portrait")
        self.assertEqual(result.unresolved[0].line_number, 2)

    def test_parser_invalid_hybrid_boolean_is_unresolved(self):
        result = parse_brief("allow_hybrid_style: sometimes")
        self.assertFalse(result.spec.allow_hybrid_style)
        self.assertEqual(result.unresolved[0].line_number, 1)


    def test_unordered_iterables_are_rejected_for_deterministic_output(self):
        with self.assertRaises(TypeError):
            PromptSpec(style_modes={"cel shading", "PBR"})

    def test_crop_visibility_conflict_is_case_and_space_insensitive(self):
        spec = PromptSpec(
            requirements=(Requirement("feet", "Show feet", requires_visible=(" feet ",)),),
            crop_excludes=("Feet",),
        )
        self.assertIn("required_detail_outside_crop", {item.code for item in validate(spec)})

    def test_self_relations_are_rejected(self):
        spec = PromptSpec(
            entities=(Entity("a", "Mira"),),
            relations=(Relation("r", "left_of", "a", "a", frame="camera"),),
        )
        self.assertIn("self_relation", {item.code for item in validate(spec)})


    def test_visual_evaluation_reports_missing_requirements(self):
        spec = PromptSpec(requirements=(
            Requirement("identity", "Preserve identity", priority="P0"),
            Requirement("feet", "Show both feet", priority="P1"),
            Requirement("pose", "Preserve the critical pose", priority="P0"),
        ))
        report = evaluate_visual_checks(
            spec, (VisualCheck("identity", "pass", "Face and hair match the reference"),)
        )
        self.assertFalse(report.complete)
        self.assertEqual(report.missing_requirement_ids, ("feet", "pose"))
        self.assertEqual(report.p0_failures, ("pose",))
        self.assertFalse(report.all_pass)

    def test_visual_evaluation_flags_p0_partial_and_unobservable(self):
        spec = PromptSpec(requirements=(
            Requirement("face", "Preserve face", priority="P0"),
            Requirement("feet", "Show feet", priority="P0"),
        ))
        report = evaluate_visual_checks(spec, (
            VisualCheck("face", "partial", "Eyes match; jawline differs"),
            VisualCheck("feet", "unobservable", "Feet are outside the crop"),
        ))
        self.assertEqual(report.p0_failures, ("face", "feet"))
        self.assertEqual(report.counts["partial"], 1)
        self.assertEqual(report.counts["unobservable"], 1)

    def test_visual_evaluation_rejects_unknown_and_duplicate_checks(self):
        spec = PromptSpec(requirements=(Requirement("face", "Preserve face"),))
        report = evaluate_visual_checks(spec, (
            VisualCheck("face", "pass", "Reference features match"),
            VisualCheck("face", "pass", "Second annotation"),
            VisualCheck("not-in-brief", "fail", "Unexpected check"),
        ))
        self.assertEqual(report.duplicate_requirement_ids, ("face",))
        self.assertEqual(report.unknown_requirement_ids, ("not-in-brief",))
        self.assertFalse(report.complete)

    def test_visual_evaluation_all_pass_requires_one_check_per_requirement(self):
        spec = PromptSpec(requirements=(
            Requirement("face", "Preserve face"),
            Requirement("pose", "Keep pose"),
        ))
        report = evaluate_visual_checks(spec, (
            VisualCheck("face", "pass", "Face matches"),
            VisualCheck("pose", "pass", "Pose matches"),
        ))
        self.assertTrue(report.complete)
        self.assertTrue(report.all_pass)

    def test_visual_check_rejects_empty_evidence(self):
        with self.assertRaises(ValueError):
            VisualCheck("face", "pass", "")

    def test_visual_evaluation_does_not_accept_unstructured_checks(self):
        with self.assertRaises(TypeError):
            evaluate_visual_checks(PromptSpec(), ("looks good",))

    def test_visual_evaluation_rejects_invalid_original_spec(self):
        spec = PromptSpec(requirements=(
            Requirement("same", "First"),
            Requirement("same", "Duplicate ID"),
        ))
        with self.assertRaises(ValueError):
            evaluate_visual_checks(spec, ())


if __name__ == "__main__":
    unittest.main()
