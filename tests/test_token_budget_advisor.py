"""Tests for capri_runtime.token_budget_advisor (S360)."""
import contextlib
import unittest


class _PytestShim:
    @staticmethod
    @contextlib.contextmanager
    def raises(exc):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"expected {exc}")


pytest = _PytestShim()

from capri_runtime.token_budget_advisor import (
    COMPLEXITY_LEVELS,
    DEPTH_LEVELS,
    Complexity,
    classify_complexity,
    estimate_input_tokens,
    response_window,
    level_tokens,
    parse_depth_signal,
    AdvisorPlan,
    advisor_plan,
)


# --- estimate_input_tokens -------------------------------------------

def test_estimate_prose():
    prose = "This is a simple prose question about how things work in general."
    assert estimate_input_tokens(prose) == int(len(prose.split()) * 1.3)


def test_estimate_code():
    code = "def add(a, b):\n    return a + b\n"
    assert estimate_input_tokens(code) == max(1, len(code) // 4)


# --- classify_complexity ---------------------------------------------

def test_classify_simple():
    assert classify_complexity("What is a JWT?").level == "simple"


def test_classify_medium():
    assert classify_complexity("How does auth work?").level == "medium"


def test_classify_medium_high():
    prompt = "Write a function that does X\n```py\ndef f(): pass\n```"
    assert classify_complexity(prompt).level == "medium_high"


def test_classify_complex():
    prompt = "Compare REST and GraphQL and analyze the trade-offs."
    assert classify_complexity(prompt).level == "complex"


def test_classify_creative():
    assert classify_complexity("Write a short story about a robot.").level == "creative"


def test_classify_multiplier_range():
    c = classify_complexity("How does auth work?")
    assert (c.mult_min, c.mult_max) == COMPLEXITY_LEVELS["medium"]


def test_complexity_frozen():
    c = classify_complexity("How does auth work?")
    with pytest.raises(Exception):
        c.level = "simple"


# --- response_window -------------------------------------------------

def test_response_window_medium():
    c = classify_complexity("How does auth work?")  # 8-20
    assert response_window(100, c) == (800, 2000)


def test_response_window_capped():
    c = classify_complexity("How does auth work?")
    assert response_window(100, c, output_limit=1000) == (800, 1000)


# --- level_tokens -----------------------------------------------------

def test_level_tokens_25():
    c = classify_complexity("How does auth work?")
    assert level_tokens(100, c, 25) == 800 + int((2000 - 800) * 0.25)


def test_level_tokens_50():
    c = classify_complexity("How does auth work?")
    assert level_tokens(100, c, 50) == 800 + int((2000 - 800) * 0.50)


def test_level_tokens_75():
    c = classify_complexity("How does auth work?")
    assert level_tokens(100, c, 75) == 800 + int((2000 - 800) * 0.75)


def test_level_tokens_100():
    c = classify_complexity("How does auth work?")
    assert level_tokens(100, c, 100) == 2000


def test_level_tokens_invalid_depth():
    c = classify_complexity("How does auth work?")
    with pytest.raises(ValueError):
        level_tokens(100, c, 30)


# --- parse_depth_signal ----------------------------------------------

def test_parse_signal_25():
    assert parse_depth_signal("1") == 25
    assert parse_depth_signal("25% depth") == 25
    assert parse_depth_signal("short version") == 25
    assert parse_depth_signal("tldr") == 25


def test_parse_signal_50():
    assert parse_depth_signal("2") == 50
    assert parse_depth_signal("balanced answer") == 50
    assert parse_depth_signal("responde al 50%") == 50


def test_parse_signal_75():
    assert parse_depth_signal("3") == 75
    assert parse_depth_signal("detailed answer") == 75


def test_parse_signal_100():
    assert parse_depth_signal("4") == 100
    assert parse_depth_signal("exhaustive answer") == 100


def test_parse_signal_spanish():
    assert parse_depth_signal("dame la version corta") == 25


def test_parse_signal_session_level_maintained():
    assert parse_depth_signal("whatever", session_level=50) == 50


def test_parse_signal_none():
    assert parse_depth_signal("whatever", session_level=None) is None


# --- advisor_plan ----------------------------------------------------

def test_advisor_plan_prose():
    plan = advisor_plan("How does authentication work in detail?")
    assert plan.content_type == "prose"
    assert plan.complexity == "medium"
    assert len(plan.level_estimates) == 4
    assert plan.level_estimates[0][0] == 25
    assert plan.level_estimates[3][0] == 100


def test_advisor_plan_presentation():
    plan = advisor_plan("How does authentication work?")
    presentation = plan.format_presentation()
    assert "Analyzing your prompt..." in presentation
    assert "Choose your depth level:" in presentation
    assert "Essential" in presentation
    assert "Exhaustive" in presentation
    assert "85-90%" in presentation


def test_advisor_plan_code():
    plan = advisor_plan("Write a function:\n```py\ndef f(): pass\n```")
    assert plan.content_type == "code"
    assert plan.complexity == "medium_high"


def test_advisor_plan_frozen():
    plan = advisor_plan("How does auth work?")
    with pytest.raises(Exception):
        plan.input_tokens = 0


def test_depth_levels_constant():
    assert DEPTH_LEVELS == (25, 50, 75, 100)


def test_complexity_levels_constant():
    assert set(COMPLEXITY_LEVELS) == {
        "simple", "medium", "medium_high", "complex", "creative",
    }


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            suite.addTest(unittest.FunctionTestCase(fn))
    return suite
