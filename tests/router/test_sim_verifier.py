"""S2.2: the replay verifier (S0.11), its sensitivity modes, and where verifier cost is charged."""

import numpy as np
import pandas as pd
import pytest

from router.data import verdicts
from router.settings import VERIFIER_RUN_USD
from router.sim import metrics, toy
from router.sim.stream import GIVE_UP, Ladder, ReplayView, replay
from router.sim.verifier import (FAIL, NO_RECORD, NO_SIGNAL, PASS, SIGNAL, UNKNOWN,
                                 HeuristicVerifier, NoiseVerifier, ReplayVerifier, Unavailable)

HAVE_X13 = verdicts.X13_VERDICTS.exists()


@pytest.fixture
def m():
    return toy.matrix()


@pytest.fixture
def v(m):
    return toy.verdict_table(m)


def test_signal_cells_give_the_recorded_verdict_and_charge_a_run(m, v):
    rv = ReplayVerifier(v)
    sig = v[v.signal]
    assert len(sig) > 0
    for r in sig.itertuples():
        c = rv.check(r.task_id, r.model)
        assert (c.verdict, c.ran, c.state) == (r.observation, True, SIGNAL)
        assert c.verdict in (PASS, FAIL)


def test_no_signal_cells_give_unknown_and_no_run(m, v):
    rv = ReplayVerifier(v)
    ns = v[~v.signal & ~v.unavailable]
    assert len(ns) > 0
    for r in ns.itertuples():
        c = rv.check(r.task_id, r.model)
        assert (c.verdict, c.ran, c.state) == (UNKNOWN, False, NO_SIGNAL)


def test_empty_cells_are_unavailable(m, v):
    rv = ReplayVerifier(v)
    assert rv.empty_cells() == {("t1", "mid")}
    with pytest.raises(Unavailable):
        rv.check("t1", "mid")


def test_task_without_record_is_unknown_with_its_own_state(m, v):
    rv = ReplayVerifier(v)
    assert not rv.has_record("t3")
    c = rv.check("t3", "strong")
    assert (c.verdict, c.ran, c.state) == (UNKNOWN, False, NO_RECORD)


def test_heuristic_is_a_labelled_sensitivity_mode_and_charges_nothing(m, v):
    h = toy.heuristic_table(v)
    hv = HeuristicVerifier(v, h)
    assert hv.sensitivity and not ReplayVerifier.sensitivity
    acc = h.set_index(["task_id", "model"]).heuristic_accept
    for r in v[~v.signal & ~v.unavailable].itertuples():
        c = hv.check(r.task_id, r.model)
        assert c.verdict == (PASS if acc[(r.task_id, r.model)] else FAIL)
        assert not c.ran
    for r in v[v.signal].itertuples():
        assert hv.check(r.task_id, r.model) == ReplayVerifier(v).check(r.task_id, r.model)


def test_noise_rates_seed_and_call_order():
    idx = pd.Index([f"t{i}" for i in range(4000)])
    truth = pd.DataFrame({"a": np.arange(4000) % 2 == 0, "b": True}, index=idx)
    nv = NoiseVerifier(truth, false_pass=0.15, false_reject=0.27, seed=3)
    assert nv.sensitivity
    pa = np.array([nv.check(t, "a").verdict == PASS for t in idx])
    assert pa[1::2].mean() == pytest.approx(0.15, abs=0.02)        # true failures passed
    assert 1 - pa[0::2].mean() == pytest.approx(0.27, abs=0.025)   # true successes rejected
    again = NoiseVerifier(truth.iloc[::-1], false_pass=0.15, false_reject=0.27, seed=3)
    assert [again.check(t, "a").verdict for t in idx[:50]] == [nv.check(t, "a").verdict for t in idx[:50]]
    other = NoiseVerifier(truth, false_pass=0.15, false_reject=0.27, seed=4)
    assert any(other.check(t, "a").verdict != nv.check(t, "a").verdict for t in idx[:200])


def test_noise_verifier_keeps_no_signal_cells_unknown(m):
    ns = pd.DataFrame(False, index=m.tasks, columns=m.models)
    ns.loc["t2", "cheap"] = True
    nv = NoiseVerifier.from_matrix(m, false_pass=0.0, false_reject=0.0, seed=0, no_signal=ns)
    assert nv.check("t2", "cheap").verdict == UNKNOWN and not nv.check("t2", "cheap").ran
    # zero noise reproduces the S0.1 truth (score 1.0), not the 0.8 partial credit
    for t in m.tasks:
        assert (nv.check(t, "strong").verdict == PASS) == (m.score.at[t, "strong"] == 1.0)


def test_verifier_cost_is_charged_only_where_a_verifier_ran(m, v):
    rv = ReplayVerifier(v)
    res = replay(Ladder(["cheap", "mid", "strong"]), ReplayView.from_matrix(m), rv, seed=0)
    o = metrics.task_outcomes(res, m)
    ran = res.calls.groupby("task_id").verifier_ran.sum()
    assert (o.n_verifier_runs == ran.reindex(o.index).fillna(0)).all()
    assert np.allclose(o.verifier_usd, o.n_verifier_runs * VERIFIER_RUN_USD)
    no_signal_tasks = [t for t in m.tasks if not v[(v.task_id == t)].signal.any()]
    assert len(no_signal_tasks) > 0
    assert (o.loc[no_signal_tasks, "verifier_usd"] == 0).all()
    assert res.calls[res.calls.state != SIGNAL].verifier_ran.sum() == 0
    o10 = metrics.task_outcomes(res, m, verifier_scale=10)
    assert np.allclose(o10.verifier_usd, 10 * o.verifier_usd)


def test_x13_unavailable_cells_must_be_unavailable_in_the_matrix(m, v):
    bad = toy.with_scores(m, m.score)
    bad.available.loc["t1", "mid"] = True
    bad.unavailable_reason.loc["t1", "mid"] = None
    with pytest.raises(ValueError, match="empty X13 cell"):
        replay(Ladder(["cheap"]), ReplayView.from_matrix(bad), ReplayVerifier(v), seed=0)


@pytest.mark.skipif(not HAVE_X13, reason="route-anything-data not downloaded to external/")
def test_real_x13_counts_and_release_availability():
    from router.data.audit import load_release
    rv = ReplayVerifier.from_x13()
    assert len(rv.empty_cells()) == 1551
    m = load_release()
    for t, mdl in rv.empty_cells():
        assert not m.available.at[t, mdl]


# ------------------------------------------------------------------- E3 (S5 spec §8, §13.4)
def _truth(n=3000):
    idx = pd.Index([f"t{i:04d}" for i in range(n)])
    return pd.DataFrame({"a": np.arange(n) % 2 == 0, "b": np.arange(n) % 3 == 0}, index=idx)


def test_noise_default_stream_is_verifier_noise():
    truth = _truth(300)
    a = NoiseVerifier(truth, false_pass=0.2, false_reject=0.1, seed=5)
    b = NoiseVerifier(truth, false_pass=0.2, false_reject=0.1, seed=5, stream="verifier_noise")
    c = NoiseVerifier(truth, false_pass=0.2, false_reject=0.1, seed=5, stream="s5_e3_noise")
    va = [a.check(t, "a").verdict for t in truth.index]
    assert va == [b.check(t, "a").verdict for t in truth.index]
    assert va != [c.check(t, "a").verdict for t in truth.index]


def test_noise_common_random_numbers_nest_over_epsilon():
    """One uniform per cell per seed and stream: a cell flipped at a lower rate is flipped at every
    higher rate, and no cell is flipped at rate 0."""
    truth = _truth()
    flips = {}
    for eps in (0.0, 0.1, 0.2, 0.3):
        nv = NoiseVerifier(truth, false_pass=eps, false_reject=eps, seed=1, stream="s5_e3_noise")
        flips[eps] = {(t, x) for t in truth.index for x in ("a", "b")
                      if (nv.check(t, x).verdict == PASS) != bool(truth.at[t, x])}
    assert not flips[0.0]
    assert flips[0.1] <= flips[0.2] <= flips[0.3] and len(flips[0.1]) < len(flips[0.3])


def test_noise_per_task_rates():
    truth = _truth()
    half = set(truth.index[: len(truth) // 2])
    fp = pd.Series([1.0 if t in half else 0.0 for t in truth.index], index=truth.index)
    nv = NoiseVerifier(truth, false_pass=fp, false_reject=0.0, seed=2, stream="s5_e3_noise")
    for t in truth.index[::7]:
        for x in ("a", "b"):
            v = nv.check(t, x).verdict
            if truth.at[t, x]:
                assert v == PASS                         # false reject 0
            else:
                assert v == (PASS if t in half else FAIL)
    with pytest.raises(ValueError):
        NoiseVerifier(truth, false_pass=fp.iloc[:-1], false_reject=0.0, seed=2)   # a task without a rate
    with pytest.raises(ValueError):
        NoiseVerifier(truth, false_pass=1.5, false_reject=0.0, seed=2)
    s = NoiseVerifier(truth, false_pass=pd.Series(0.3, index=truth.index), false_reject=0.1, seed=2)
    f = NoiseVerifier(truth, false_pass=0.3, false_reject=0.1, seed=2)
    assert all(s.check(t, "b").verdict == f.check(t, "b").verdict for t in truth.index[:500])


def test_noise_default_reproduces_the_pre_s5_formula():
    """§13.4: with its defaults NoiseVerifier gives the draws of the S2 code (one uniform per cell from
    stream `verifier_noise`, flip below the class's rate)."""
    from router.sim.stats import rng
    truth = _truth(500)
    nv = NoiseVerifier(truth, false_pass=0.17, false_reject=0.23, seed=9)
    cells = truth.sort_index().sort_index(axis=1)
    u = rng(9, "verifier_noise").random(cells.shape)
    old = cells.to_numpy() ^ np.where(cells.to_numpy(), u < 0.23, u < 0.17)
    new = np.array([[nv.check(t, x).verdict == PASS for x in cells.columns] for t in cells.index])
    assert (old == new).all()
