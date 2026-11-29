"""Router v4 (docs/research/S5_spec.md §3, §12.2): v1's table plus the cheap-first ladder with the
rescue classifier as one more menu candidate. Hand examples of the walk, the give-up rule at decision
time, v4 equal to v1 wherever the ladder is not chosen, and the S2 garbage, true-label and one-sided
shuffled-label checks."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from router.baselines.common import ACCEPT, ESCALATE, success
from router.baselines.run import run_dev, shuffled_check_fails, shuffled_mean_interval
from router.core.policy import RouterV1
from router.core.rescue import Walk
from router.core.v4 import LADDER, RouterV4, walk_outcome
from router.sim import stream, toy
from router.sim.stream import ReplayView, replay
from router.sim.verifier import FAIL, PASS, UNKNOWN

from tests.router.test_core_v2 import HAVE_X13, _decisions, _Raising, real_dev, toy_setup

COLS = ["action", "final_model", "accepted", "cost_usd", "n_calls"]


def test_names():
    assert RouterV4().name == "router_v4" and RouterV4(ACCEPT).name == "router_v4_accept"
    assert RouterV4(margin=0.05).name == "router_v4_m0.05"
    assert RouterV4(max_loss=1.0).name == "router_v4_L1"
    with pytest.raises(ValueError):
        RouterV4("both")


def test_walk_outcome_by_hand():
    w = Walk.walk(["a", "b", "c"], {"a": FAIL, "b": UNKNOWN, "c": PASS}, {"a": 1.0, "b": 2.0, "c": 4.0},
                  {"a": False, "b": True, "c": True})
    assert walk_outcome(w, {}, "t") == (True, 7.0)                 # full ladder, last rung accepted
    assert walk_outcome(w, {("t", 0): True}, "t") == (False, 1.0)  # give up after rung a
    assert walk_outcome(w, {("t", 1): True}, "t") == (False, 3.0)
    wa = Walk.walk(["a", "b", "c"], {"a": FAIL, "b": UNKNOWN, "c": PASS}, {"a": 1.0, "b": 2.0, "c": 4.0},
                   {"a": False, "b": True, "c": True}, on_unknown_accept=True)
    assert walk_outcome(wa, {}, "t") == (True, 3.0)                # accept mode stops on UNKNOWN


def _fold(b, m, ctx, folds, f=0):
    tr, te = folds.index[folds != f], folds.index[folds == f]
    fctx = replace(ctx, exclude_problems=frozenset(te))
    r = b.fit(m.subset(list(tr)), fctx)
    res = replay(r, ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te)), ctx.verifier, seed=3)
    return r, res


@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_v4_equals_v1_where_the_ladder_is_not_chosen(mode):
    m, ctx, folds = toy_setup()
    o4 = run_dev(RouterV4(mode), m, ctx, folds, seed=0)
    o1 = run_dev(RouterV1(mode=mode), m, ctx, folds, seed=0)
    for f in o4.attrs["fits"]:
        tab = f["table"]
        assert set(tab) == set(next(x for x in o1.attrs["fits"] if x["fold"] == f["fold"])["table"])
    same = []
    for f4, f1 in zip(o4.attrs["fits"], o1.attrs["fits"]):
        for g, name in f4["table"].items():
            if not name.startswith("ladder:"):
                assert name == f1["table"][g]
                same.append(g)
    assert same                                      # the check is not vacuous


@pytest.mark.parametrize("t", [0.0, 1.5])
def test_give_up_rule_at_decision_time(t):
    """t = 0: never give up (the full ladder); t above 1: give up at every decision point."""
    m, ctx, folds = toy_setup()
    r, _ = _fold(RouterV4(), m, ctx, folds)
    r.rescue.t = t
    for g in r.table_:
        r.table_[g] = LADDER                          # route every group by its ladder
    te = folds.index[folds == 0]
    r.chosen["give_up"] = {}
    res = replay(r, ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te)), ctx.verifier, seed=3)
    n_give = int((res.tasks.action == "give_up").sum())
    multi = [g for g, lad in r.ladders.items() if len(lad) > 1]
    if t == 0.0:
        assert n_give == 0
    elif multi:
        assert n_give == len(r.chosen["give_up"]) and n_give > 0
        assert all(x["after"] == 1 for x in r.chosen["give_up"].values())


@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_v4_ignores_scored_tasks_scores_and_costs(mode):
    m, ctx, folds = toy_setup()
    g = np.random.default_rng(99)
    te, tr = folds.index[folds == 0], folds.index[folds != 0]
    fctx = replace(ctx, exclude_problems=frozenset(te))
    sc, co = m.score.copy(), m.cost.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    co.loc[te] = g.random((len(te), len(m.models)))
    z = toy.with_scores(m, sc)
    z.cost.loc[:, :] = co.to_numpy()
    b = RouterV4(mode)
    a = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te)), ctx.verifier, seed=3)
    y = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(z.subset(list(te)), ctx.content.reindex(te)), ctx.verifier, seed=3)
    assert _decisions(a) == _decisions(y)


def test_v4_never_reads_a_true_label(monkeypatch):
    m, ctx, folds = toy_setup()
    base = run_dev(RouterV4(), m, ctx, folds, seed=0)
    orig = stream.TaskHandle
    monkeypatch.setattr(stream, "TaskHandle", lambda key, content, info: orig(key, content, _Raising()))
    pd.testing.assert_frame_equal(base, run_dev(RouterV4(), m, ctx, folds, seed=0))


@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_v4_shuffled_labels_one_sided_toy(mode):
    b = RouterV4(mode)
    m, ctx, folds = toy_setup(n=150)
    ok = success(m)
    random_expected = float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    gain = run_dev(b, m, ctx, folds, seed=0)["accepted"].mean() - random_expected
    shuffled = [run_dev(b, m, ctx, folds, seed=0, shuffle_seed=s)["accepted"].mean() for s in range(10)]
    assert np.mean(shuffled) - random_expected < 0.08, np.mean(shuffled)
    assert gain > 0.15, gain


@pytest.mark.skipif(not HAVE_X13, reason="route-anything-data not downloaded to external/")
@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_real_dev_v4_garbage_scores_and_shuffled_labels(mode):
    from router.experiments.s2_baselines import N_SHUFFLES
    from router.sim import metrics
    m, ctx, folds = real_dev()
    b = RouterV4(mode)
    g = np.random.default_rng(5)
    te, tr = folds.index[folds == 0], folds.index[folds != 0]
    fctx = replace(ctx, exclude_problems=frozenset(ctx.problem_of.reindex(te)))
    sc = m.score.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    gm = toy.with_scores(m, sc)
    a = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(m.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    z = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(gm.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    assert _decisions(a) == _decisions(z)
    ok = success(m)
    random_expected = 100 * float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    accs = [metrics.acceptance(run_dev(b, m, ctx, folds, seed=0, shuffle_seed=k)) for k in range(N_SHUFFLES)]
    mean, lo, hi = shuffled_mean_interval(accs)
    assert not shuffled_check_fails(lo, random_expected), (random_expected, (mean, lo, hi))


# ------------------------------------------------------- router_v4_ladder (S5 spec §13.1, §13.2)
def test_ladder_names():
    assert RouterV4(force_ladder=True).name == "router_v4_ladder"
    assert RouterV4(ACCEPT, force_ladder=True).name == "router_v4_ladder_accept"
    assert RouterV4(ACCEPT, max_loss=0.5, force_ladder=True).name == "router_v4_ladder_accept_L0.5"


@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_forced_ladder_table_rule(mode):
    """Multi-rung groups take the ladder; single-rung groups and the pool row keep router_v4's choice;
    the ladders, classifier and t are router_v4's."""
    m, ctx, folds = toy_setup()
    n_multi = 0
    for f in sorted(folds.unique()):
        r4, _ = _fold(RouterV4(mode), m, ctx, folds, int(f))
        rl, _ = _fold(RouterV4(mode, force_ladder=True), m, ctx, folds, int(f))
        assert rl.ladders == r4.ladders and rl.rescue.t == r4.rescue.t
        assert rl.pool == r4.pool
        for g, lad in rl.ladders.items():
            if len(lad) >= 2:
                assert rl.table_[g] == LADDER
                n_multi += 1
            else:
                assert rl.table_[g] == r4.table_[g]
    assert n_multi > 0                                  # the rule is exercised


@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_forced_ladder_equals_v4_where_v4_chose_every_multi_rung_ladder(mode, monkeypatch):
    """With Rule A made to pick the ladder wherever it is a candidate, v4 and v4_ladder coincide."""
    from router.core import lookup as L
    m, ctx, folds = toy_setup()
    monkeypatch.setattr(L, "choose", lambda a, c, n_direct, margin: len(a) - 1)
    o4 = run_dev(RouterV4(mode), m, ctx, folds, seed=0)
    ol = run_dev(RouterV4(mode, force_ladder=True), m, ctx, folds, seed=0)
    pd.testing.assert_frame_equal(o4[COLS], ol[COLS])


def test_give_up_rule_hook_replaces_the_classifier():
    """The reference hook: never giving up gives the full ladder; giving up everywhere gives up at
    the first decision point; the rule sees the remaining available rungs."""
    m, ctx, folds = toy_setup()
    te = folds.index[folds == 0]
    view = ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te))
    seen = []
    outs = {}
    for name, rule in (("never", lambda t, later: seen.append(len(later)) or False),
                       ("always", lambda t, later: True)):
        r, _ = _fold(RouterV4(force_ladder=True), m, ctx, folds)
        r.rescue.t = 2.0                                # would give up everywhere if consulted
        r.give_up_rule = rule
        r.chosen["give_up"] = {}
        outs[name] = replay(r, view, ctx.verifier, seed=3)
    assert seen and min(seen) >= 1
    assert int((outs["never"].tasks.action == "give_up").sum()) == 0
    assert int((outs["always"].tasks.action == "give_up").sum()) > 0
    assert (outs["always"].tasks.n_calls <= outs["never"].tasks.n_calls).all()
