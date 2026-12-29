"""Tests for capri_runtime.safety_guard (S356). Arena blob 239b92df; harness shim only, assertions unchanged."""
import contextlib
import unittest


class _Mark:
    @staticmethod
    def parametrize(argnames, argvalues):
        def deco(fn):
            fn._params = (argnames, argvalues)
            return fn
        return deco


class _PytestShim:
    mark = _Mark()

    @staticmethod
    @contextlib.contextmanager
    def raises(exc):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"expected {exc}")


pytest = _PytestShim()


from capri_runtime.safety_guard import (
    DESTRUCTIVE_PATTERNS,
    CommandVerdict,
    classify_command,
    FreezeScope,
    guard_verdict,
    GUARD_SAFE,
    GUARD_DESTRUCTIVE,
    GUARD_BLOCKED,
)


# --- classify_command: safe commands ---------------------------------

def test_safe_command():
    v = classify_command("git status")
    assert v.level == GUARD_SAFE
    assert v.matched == ()
    assert v.needs_confirmation is False


def test_safe_benign_rm():
    assert classify_command("rm file.txt").level == GUARD_SAFE


def test_safe_benign_chmod():
    assert classify_command("chmod 644 file").level == GUARD_SAFE


def test_safe_git_push_normal():
    assert classify_command("git push origin main").level == GUARD_SAFE


# --- classify_command: destructive patterns -------------------------

def test_rm_rf_detected():
    v = classify_command("rm -rf /")
    assert v.level == GUARD_DESTRUCTIVE
    assert "rm_rf" in v.matched
    assert v.needs_confirmation is True


def test_rm_rf_home():
    assert "rm_rf" in classify_command("rm -rf ~").matched


def test_git_push_force():
    assert "git_push_force" in classify_command("git push --force").matched
    assert "git_push_force" in classify_command("git push -f origin main").matched


def test_git_reset_hard():
    assert "git_reset_hard" in classify_command("git reset --hard HEAD~3").matched


def test_git_checkout_dot():
    assert "git_checkout_dot" in classify_command("git checkout .").matched


def test_drop_table():
    assert "drop_table" in classify_command("DROP TABLE users;").matched


def test_drop_database():
    assert "drop_database" in classify_command("drop database prod;").matched


def test_docker_prune():
    assert "docker_prune" in classify_command("docker system prune -a").matched


def test_kubectl_delete():
    assert "kubectl_delete" in classify_command("kubectl delete pod x").matched


def test_chmod_777():
    assert "chmod_777" in classify_command("chmod 777 file.sh").matched


def test_sudo_rm():
    assert "sudo_rm" in classify_command("sudo rm -i file").matched


def test_npm_publish():
    assert "npm_publish" in classify_command("npm publish").matched


def test_no_verify():
    assert "no_verify" in classify_command("npm test --no-verify").matched


def test_destructive_has_suggestion():
    v = classify_command("rm -rf /")
    assert v.suggestion


def test_destructive_patterns_catalog():
    assert len(DESTRUCTIVE_PATTERNS) == 13


# --- FreezeScope -----------------------------------------------------

def test_freeze_allows_inside_root():
    fs = FreezeScope("src/components")
    assert fs.allows_write("src/components/button.jsx") is True
    assert fs.allows_write("src/components/nested/x.jsx") is True


def test_freeze_blocks_outside_root():
    fs = FreezeScope("src/components")
    assert fs.allows_write("src/api/x.py") is False


def test_freeze_blocks_escape():
    fs = FreezeScope("src/components")
    assert fs.allows_write("../escape") is False


def test_freeze_root_itself_allowed():
    fs = FreezeScope("src/components")
    assert fs.allows_write("src/components") is True


# --- guard_verdict (Careful + Freeze combined) ----------------------

def test_guard_safe_no_command_no_freeze():
    assert guard_verdict(command="git status") == GUARD_SAFE


def test_guard_destructive_command():
    assert guard_verdict(command="rm -rf /") == GUARD_DESTRUCTIVE


def test_guard_blocked_outside_scope():
    fs = FreezeScope("src/components")
    assert guard_verdict(command="git status", write_target="src/api/x", freeze=fs) == GUARD_BLOCKED


def test_guard_allowed_in_scope():
    fs = FreezeScope("src/components")
    assert guard_verdict(command="git status", write_target="src/components/x", freeze=fs) == GUARD_SAFE


def test_guard_blocked_beats_destructive():
    fs = FreezeScope("src/components")
    # Both a destructive command and a scope violation: blocked wins.
    assert guard_verdict(command="rm -rf /", write_target="src/api/x", freeze=fs) == GUARD_BLOCKED


# --- immutability ----------------------------------------------------

def test_command_verdict_is_frozen():
    v = classify_command("git status")
    with pytest.raises(Exception):
        v.level = GUARD_DESTRUCTIVE

def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            if hasattr(fn, "_params"):
                argnames, argvalues = fn._params
                names = list(argnames)
                for i, values in enumerate(argvalues):
                    kwargs = dict(zip(names, values))
                    suite.addTest(unittest.FunctionTestCase(
                        lambda fn=fn, kwargs=kwargs: fn(**kwargs),
                        description=f"{name}[{i}]"))
            else:
                suite.addTest(unittest.FunctionTestCase(fn))
    return suite
