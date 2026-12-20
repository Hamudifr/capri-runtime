import hashlib
import json
import unittest

from capri_core.repository_corpus import (
    REPOSITORY_CORPUS_SCHEMA,
    RepositoryCorpusError,
    build_repository_corpus,
    split_for_repository_task,
    validate_repository_corpus_artifact,
)

REVISION = "a" * 40
SOURCE = b"def execute():\n    return True\n"


def example(example_id="example-1", task_id="task-1", **overrides):
    values = {
        "example_id": example_id,
        "task_id": task_id,
        "capability": "tool_authority",
        "prompt": "Does model output authorize tool execution?",
        "completion": "No. The trusted host supplies identity and permission.",
        "source_paths": ["capri_core/tools.py"],
    }
    values.update(overrides)
    return values


class RepositoryCorpusTests(unittest.TestCase):
    def test_builds_canonical_provenance_bound_artifact(self):
        artifact = build_repository_corpus(
            [example()],
            {"capri_core/tools.py": SOURCE},
            source_revision=REVISION,
        )
        row = json.loads(artifact.examples_jsonl)
        manifest = json.loads(artifact.manifest_json)
        self.assertEqual(row["schema_version"], REPOSITORY_CORPUS_SCHEMA)
        self.assertEqual(row["source_revision"], REVISION)
        self.assertEqual(row["source_hashes"]["capri_core/tools.py"], hashlib.sha256(SOURCE).hexdigest())
        self.assertEqual(manifest["examples_sha256"], artifact.examples_sha256)
        self.assertEqual(manifest["training_status"], "candidate_unreviewed_not_authorized")
        self.assertEqual(artifact.example_count, 1)
        verified = validate_repository_corpus_artifact(artifact)
        self.assertEqual(verified["examples_sha256"], artifact.examples_sha256)
        self.assertEqual(verified["training_status"], "candidate_unreviewed_not_authorized")
        with self.assertRaises(TypeError):
            artifact.split_counts["train"] = 999

    def test_output_is_deterministic_independent_of_input_order(self):
        first = build_repository_corpus(
            [example("b", "task-b", prompt="Question B", completion="Answer B"), example("a", "task-a", prompt="Question A", completion="Answer A")],
            {"capri_core/tools.py": SOURCE},
            source_revision=REVISION,
        )
        second = build_repository_corpus(
            [example("a", "task-a", prompt="Question A", completion="Answer A"), example("b", "task-b", prompt="Question B", completion="Answer B")],
            {"capri_core/tools.py": SOURCE},
            source_revision=REVISION,
        )
        self.assertEqual(first.examples_jsonl, second.examples_jsonl)
        self.assertEqual(first.manifest_json, second.manifest_json)

    def test_related_examples_share_one_partition(self):
        first = split_for_repository_task("shared-task")
        second = split_for_repository_task("shared-task")
        self.assertEqual(first, second)
        self.assertIn(first, {"train", "validation", "test"})


    def test_artifact_revalidation_detects_jsonl_tampering(self):
        from dataclasses import replace

        artifact = build_repository_corpus(
            [example()],
            {"capri_core/tools.py": SOURCE},
            source_revision=REVISION,
        )
        tampered = replace(artifact, examples_jsonl=artifact.examples_jsonl.replace("trusted host", "untrusted host"))
        with self.assertRaisesRegex(RepositoryCorpusError, "digest mismatch"):
            validate_repository_corpus_artifact(tampered)

    def test_artifact_revalidation_detects_manifest_tampering(self):
        from dataclasses import replace

        artifact = build_repository_corpus(
            [example()],
            {"capri_core/tools.py": SOURCE},
            source_revision=REVISION,
        )
        tampered = replace(artifact, manifest_json=artifact.manifest_json.replace("candidate_unreviewed_not_authorized", "approved"))
        with self.assertRaisesRegex(RepositoryCorpusError, "digest mismatch"):
            validate_repository_corpus_artifact(tampered)

    def test_split_helper_rejects_invalid_task_identifiers(self):
        for task_id in ("", "bad task", "../path", "x" * 129, None):
            with self.subTest(task_id=task_id):
                with self.assertRaises(RepositoryCorpusError):
                    split_for_repository_task(task_id)

    def test_rejects_non_commit_revision(self):
        with self.assertRaises(RepositoryCorpusError):
            build_repository_corpus([example()], {"capri_core/tools.py": SOURCE}, source_revision="main")

    def test_rejects_source_outside_allowlist(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "allowlist"):
            build_repository_corpus([example(source_paths=[".github/workflows/ci.yml"])],
                                    {".github/workflows/ci.yml": SOURCE}, source_revision=REVISION)

    def test_rejects_path_traversal(self):
        with self.assertRaises(RepositoryCorpusError):
            build_repository_corpus([example(source_paths=["docs/../secrets.txt"])],
                                    {"docs/../secrets.txt": SOURCE}, source_revision=REVISION)

    def test_rejects_missing_source_snapshot(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "absent"):
            build_repository_corpus([example()], {"docs/other.md": SOURCE}, source_revision=REVISION)

    def test_rejects_secret_like_source_material(self):
        secret = b'api_key="sk-proj-12345678901234567890"'
        with self.assertRaisesRegex(RepositoryCorpusError, "secret pattern"):
            build_repository_corpus([example()], {"capri_core/tools.py": secret}, source_revision=REVISION)

    def test_rejects_secret_like_example_text(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "secret pattern"):
            build_repository_corpus(
                [example(completion='Use api_key="very-long-secret-value-1234"')],
                {"capri_core/tools.py": SOURCE},
                source_revision=REVISION,
            )

    def test_rejects_duplicate_ids_and_duplicate_pairs(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "duplicate example_id"):
            build_repository_corpus(
                [example(), example(task_id="task-2")],
                {"capri_core/tools.py": SOURCE},
                source_revision=REVISION,
            )
        with self.assertRaisesRegex(RepositoryCorpusError, "duplicate normalized"):
            build_repository_corpus(
                [example(), example(example_id="example-2", task_id="task-2")],
                {"capri_core/tools.py": SOURCE},
                source_revision=REVISION,
            )


    def test_rejects_invalid_utf8_source_snapshot(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "valid UTF-8"):
            build_repository_corpus(
                [example()],
                {"capri_core/tools.py": bytes([255, 254])},
                source_revision=REVISION,
            )

    def test_rejects_oversized_source_snapshot(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "per-file size"):
            build_repository_corpus(
                [example()],
                {"capri_core/tools.py": b"x" * (2 * 1024 * 1024 + 1)},
                source_revision=REVISION,
            )

    def test_rejects_secret_like_example_metadata(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "metadata"):
            build_repository_corpus(
                [example(example_id="ghp_" + "A" * 24)],
                {"capri_core/tools.py": SOURCE},
                source_revision=REVISION,
            )

    def test_rejects_unknown_fields(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "exactly"):
            build_repository_corpus(
                [example(unreviewed_score=1.0)],
                {"capri_core/tools.py": SOURCE},
                source_revision=REVISION,
            )

    def test_rejects_non_bytes_source_snapshot(self):
        with self.assertRaisesRegex(RepositoryCorpusError, "exact bytes"):
            build_repository_corpus(
                [example()],
                {"capri_core/tools.py": "not bytes"},
                source_revision=REVISION,
            )


if __name__ == "__main__":
    unittest.main()
