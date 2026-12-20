"""Tests for capri_runtime.recursive_decision_ledger (S320)."""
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


pytest = _PytestShim()  # harness shim only: CI runs unittest, no pytest; assertions unchanged

from capri_runtime.recursive_decision_ledger import (
    ACCEPT,
    WATCH,
    REJECT,
    DECAY_WATCH,
    NEEDS_REPLAY,
    DECISION_MARKS,
    Candidate,
    Rollout,
    DecisionLedger,
)


def _rollout(rid="1", cands=(("A", 10.0),), prior=0.0, ens=True, rec=True,
             lat=True, live=True):
    return Rollout(
        rollout_id=rid,
        candidates=tuple(Candidate(i, s) for i, s in cands),
        prior_winner_score=prior,
        ensemble_match=ens,
        recursive_match=rec,
        latest_match=lat,
        live_approved=live,
    )


# --- Rollout properties --------------------------------------------

def test_top_candidate_and_score():
    r = _rollout(cands=(("A", 5.0), ("B", 9.0), ("C", 7.0)))
    assert r.top_candidate.id == "B"
    assert r.top_score == 9.0


def test_top_candidate_id_tie_break():
    r = _rollout(cands=(("A", 9.0), ("B", 9.0)))
    # equal scores break by id (higher id wins)
    assert r.top_candidate.id == "B"


def test_top_candidate_empty():
    r = Rollout("1", (), 0.0, True, True, True, True)
    assert r.top_candidate is None
    assert r.top_score is None


def test_beats_prior():
    assert _rollout(cands=(("A", 10.0),), prior=8.0).beats_prior is True
    assert _rollout(cands=(("A", 8.0),), prior=8.0).beats_prior is False
    assert _rollout(cands=(("A", 5.0),), prior=8.0).beats_prior is False


def test_coherence_holds_requires_all_three():
    assert _rollout(ens=True, rec=True, lat=True).coherence_holds is True
    assert _rollout(ens=False).coherence_holds is False
    assert _rollout(rec=False).coherence_holds is False
    assert _rollout(lat=False).coherence_holds is False


def test_promoted_requires_all_gates():
    # beats + coherence + live approval
    assert _rollout(cands=(("A", 10.0),), prior=8.0,
                    ens=True, rec=True, lat=True, live=True).promoted is True
    # live approval missing
    assert _rollout(cands=(("A", 10.0),), prior=8.0, live=False).promoted is False
    # coherence missing
    assert _rollout(cands=(("A", 10.0),), prior=8.0, rec=False).promoted is False
    # does not beat
    assert _rollout(cands=(("A", 5.0),), prior=8.0).promoted is False


def test_decision_mark_constants():
    assert set(DECISION_MARKS) == {ACCEPT, WATCH, REJECT, DECAY_WATCH, NEEDS_REPLAY}


# --- DecisionLedger: the promotion gate ----------------------------

def test_promotion_when_all_gates_pass():
    ledger = DecisionLedger()
    result = ledger.record(_rollout(cands=(("A", 10.0),), prior=8.0))
    assert result["promoted"] is True
    assert ledger.winner.id == "A"


def test_live_approval_blocks_promotion():
    ledger = DecisionLedger()
    ledger.record(_rollout(cands=(("A", 10.0),), prior=0.0))
    result = ledger.record(_rollout(rid="2", cands=(("B", 20.0),), prior=10.0,
                                    live=False))
    assert result["promoted"] is False
    assert result["reason"] == "live action not approved"
    assert ledger.winner.id == "A"


def test_coherence_failure_blocks_promotion():
    ledger = DecisionLedger()
    ledger.record(_rollout(cands=(("A", 10.0),), prior=0.0))
    result = ledger.record(_rollout(rid="2", cands=(("B", 20.0),), prior=10.0,
                                    rec=False))
    assert result["promoted"] is False
    assert result["reason"] == "coherence mark failed"
    assert ledger.winner.id == "A"


def test_no_beat_blocks_promotion():
    ledger = DecisionLedger()
    ledger.record(_rollout(cands=(("A", 10.0),), prior=0.0))
    result = ledger.record(_rollout(rid="2", cands=(("B", 5.0),), prior=10.0))
    assert result["promoted"] is False
    assert result["reason"] == "does not beat the prior winner"
    assert ledger.winner.id == "A"


def test_winner_advancement():
    ledger = DecisionLedger()
    ledger.record(_rollout(cands=(("A", 10.0),), prior=0.0))
    assert ledger.winner.id == "A"
    ledger.record(_rollout(rid="2", cands=(("B", 20.0),), prior=10.0))
    assert ledger.winner.id == "B"


def test_no_beat_no_advance():
    ledger = DecisionLedger()
    ledger.record(_rollout(cands=(("A", 10.0),), prior=0.0))
    ledger.record(_rollout(rid="2", cands=(("B", 7.0),), prior=10.0))
    # B does not beat A, so the winner does not advance
    assert ledger.winner.id == "A"


def test_no_winner_fallback_establishes_baseline():
    ledger = DecisionLedger()
    # No prior winner: a coherent, approved rollout establishes the baseline
    # even though it cannot beat a prior (there is none).
    result = ledger.record(_rollout(cands=(("A", 5.0),), prior=100.0))
    assert result["promoted"] is True
    assert ledger.winner.id == "A"


def test_no_winner_fallback_blocked_without_approval():
    ledger = DecisionLedger()
    result = ledger.record(_rollout(cands=(("A", 5.0),), prior=100.0, live=False))
    assert result["promoted"] is False
    assert ledger.winner is None


def test_winner_property_initial_is_none():
    assert DecisionLedger().winner is None


def test_fifo_eviction():
    ledger = DecisionLedger(max_rollouts=2)
    ledger.record(_rollout(rid="1", cands=(("A", 10.0),), prior=0.0))
    ledger.record(_rollout(rid="2", cands=(("B", 10.0),), prior=0.0))
    ledger.record(_rollout(rid="3", cands=(("C", 10.0),), prior=0.0))
    assert len(ledger) == 2
    assert [r.rollout_id for r in ledger.rollouts] == ["2", "3"]


def test_immutable_rollout_view():
    cand = Candidate("A", 10.0)
    r = Rollout("1", (cand,), 0.0, True, True, True, True)
    ledger = DecisionLedger()
    ledger.record(r)
    # Mutating the original candidate does not change the stored view.
    cand.score = 999.0
    assert ledger.rollouts[0].top_candidate.score == 10.0


def test_invalid_input_rejection():
    ledger = DecisionLedger()
    with pytest.raises(TypeError):
        ledger.record("not a rollout")


def test_record_returns_current_winner():
    ledger = DecisionLedger()
    ledger.record(_rollout(cands=(("A", 10.0),), prior=0.0))
    result = ledger.record(_rollout(rid="2", cands=(("B", 5.0),), prior=10.0))
    assert result["winner"].id == "A"
    assert result["promoted"] is False


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            if hasattr(fn, "_params"):
                argnames, argvalues = fn._params
                names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
                for i, values in enumerate(argvalues):
                    kwargs = dict(zip(names, values if isinstance(values, tuple) else (values,)))
                    suite.addTest(unittest.FunctionTestCase(
                        lambda fn=fn, kwargs=kwargs: fn(**kwargs),
                        description=f"{name}[{i}]"))
            else:
                suite.addTest(unittest.FunctionTestCase(fn))
    return suite
