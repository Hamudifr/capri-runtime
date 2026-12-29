"""Metadata contract for the CPython 3.15-only support policy (issue #338)."""

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _accepts(spec: str, version: tuple[int, int]) -> bool:
    for clause in spec.split(","):
        clause = clause.strip()
        if clause.startswith(">="):
            bound = tuple(int(p) for p in clause[2:].split("."))
            if version < bound:
                return False
        elif clause.startswith("<"):
            bound = tuple(int(p) for p in clause[1:].split("."))
            if version >= bound:
                return False
        else:  # pragma: no cover - guards against silent spec drift
            raise AssertionError(f"unsupported specifier clause: {clause!r}")
    return True


class PythonSupportMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (ROOT / "pyproject.toml").open("rb") as handle:
            cls.project = tomllib.load(handle)["project"]

    def test_requires_python_is_315_only(self) -> None:
        spec = self.project["requires-python"]
        self.assertEqual(spec, ">=3.15,<3.16")
        self.assertTrue(_accepts(spec, (3, 15)))
        self.assertFalse(_accepts(spec, (3, 14)))
        self.assertFalse(_accepts(spec, (3, 16)))

    def test_classifier_agrees(self) -> None:
        classifiers = self.project["classifiers"]
        self.assertIn("Programming Language :: Python :: 3.15", classifiers)
        python_minors = [
            c for c in classifiers
            if c.startswith("Programming Language :: Python :: 3.")
        ]
        self.assertEqual(python_minors, ["Programming Language :: Python :: 3.15"])


if __name__ == "__main__":
    unittest.main()
