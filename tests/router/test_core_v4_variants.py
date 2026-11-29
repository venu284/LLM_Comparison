"""S5.5 candidates (docs/research/S5_5_spec.md §9.2-§9.4): `router_v4_uacc`, `router_v4_pool` and
`router_v1_knn`. Names, hand examples, the joint loss budget, no scored-fold problem in the pool's
classifier, the kNN residual, and the S2 garbage, true-label and one-sided shuffled-label checks
(toy data; the real-data garbage test here; the real-data shuffled-label check is in
`s5_5_cands`' outputs)."""

import math
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from router.baselines.common import ACCEPT, ESCALATE, success
from router.baselines.run import run_dev
from router.core import rescue as R
from router.core.knn_residual import (LAMBDAS, RouterV1KNN, adjusted, choose_lambda,
                                      neighbour_means, weight)
from router.core.policy import RouterV1
from router.core.v4 import LADDER, RouterV4
from router.core.v4_variants import NEVER, RouterV4Pool, RouterV4Uacc, accept_rows, uacc_verdicts
from router.sim import stream, toy
from router.sim.stream import ReplayView, replay
from router.sim.verifier import FAIL, PASS, UNKNOWN

from tests.router.test_core_v2 import HAVE_X13, _decisions, _Raising, toy_setup


def stub_embed(texts):
    """Deterministic bag-of-words hashing into 32 dimensions, unit norm."""
    out = np.zeros((len(texts), 32))
    for i, t in enumerate(texts):
        for w in t.split():
            out[i, zlib.crc32(w.encode()) % 32] += 1.0
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1.0, n)


def setup(n=200):
    m, ctx, folds = toy_setup(n=n)
    return m, replace(ctx, embed=stub_embed), folds


def versions(m):
    return [RouterV4Uacc(), RouterV4Uacc(force_ladder=True), RouterV4Pool(pool=m),
            RouterV4Pool(ACCEPT, pool=m), RouterV1KNN(), RouterV1KNN(ACCEPT)]


# ------------------------------------------------------------------------------------- names
def test_names():
    assert RouterV4Uacc().name == "router_v4_uacc"
    assert RouterV4Uacc(margin=0.15).name == "router_v4_uacc_m0.15"
    assert RouterV4Uacc(force_ladder=True).name == "router_v4_uacc_ladder"
    assert RouterV4Pool().name == "router_v4_pool" and RouterV4Pool(ACCEPT).name == "router_v4_pool_accept"
    assert RouterV4Pool(ACCEPT, margin=0.3).name == "router_v4_pool_accept_m0.3"
    assert RouterV1KNN().name == "router_v1_knn" and RouterV1KNN(ACCEPT, margin=0.2).name == "router_v1_knn_accept_m0.2"
    with pytest.raises(ValueError):
        RouterV4Uacc(ACCEPT)
    with pytest.raises(ValueError):
        RouterV4Pool(force_ladder=True)


# ------------------------------------------------------------------------------------- uacc
def test_accept_rows_and_uacc_verdicts_by_hand():
    v = pd.DataFrame({"a": [UNKNOWN, PASS], "b": [FAIL, UNKNOWN]}, index=["t1", "t2"], dtype=object)
    ok = pd.DataFrame({"a": [True, True], "b": [False, False]}, index=["t1", "t2"])
    rows = accept_rows(v, ok, ["a", "b"])
    assert list(zip(rows.task_id, rows.model, rows.y)) == [("t1", "a", 1), ("t2", "b", 0)]
    acc = pd.DataFrame({"a": [True, False], "b": [False, False]}, index=["t1", "t2"])
    u = uacc_verdicts(v, acc)
    assert u.at["t1", "a"] == PASS and u.at["t2", "b"] == UNKNOWN and u.at["t1", "b"] == FAIL


def test_uacc_joint_budget_and_rows_in_every_family():
    m, ctx, folds = setup()
    o = run_dev(RouterV4Uacc(), m, ctx, folds, seed=0)
    for f in o.attrs["fits"]:
        ch = f["chosen"]
        assert ch["loss_acc"] <= 2.0 + 1e-9
        assert ch["rescue_budget"] == pytest.approx(2.0 - ch["loss_acc"], abs=1e-9)
        assert ch["accept_rows"] == sum(ch["accept_rows_by_family"].values())
        trace = ch["t_acc_trace"]
        assert all(x["loss"] > 2.0 for x in trace[:-1])             # the lowest threshold in budget
        assert trace[-1]["loss"] <= 2.0 + 1e-9


def test_uacc_with_lower_budget_accepts_less():
    m, ctx, folds = setup()
    tr = folds.index[folds != 0]
    fctx = replace(ctx, exclude_problems=frozenset(folds.index[folds == 0]))
    a = RouterV4Uacc(max_loss=0.0).fit(m.subset(list(tr)), fctx).chosen
    b = RouterV4Uacc(max_loss=8.0).fit(m.subset(list(tr)), fctx).chosen
    ta = math.inf if a["t_acc_never"] else a["t_acc"]
    tb = math.inf if b["t_acc_never"] else b["t_acc"]
    assert tb <= ta and a["loss_acc"] <= 1e-9


@pytest.mark.parametrize("t_acc", [0.0, NEVER])
def test_uacc_accept_at_decision_time(t_acc):
    """t_acc = 0: the first UNKNOWN rung with a later rung is accepted; never: no UNKNOWN is
    accepted before the last rung."""
    m, ctx, folds = setup()
    tr, te = folds.index[folds != 0], folds.index[folds == 0]
    fctx = replace(ctx, exclude_problems=frozenset(te))
    r = RouterV4Uacc(force_ladder=True).fit(m.subset(list(tr)), fctx)
    r.accept_model.t_acc = t_acc
    r.rescue.t = 0.0                                             # never give up
    for g in r.table_:
        r.table_[g] = LADDER
    res = replay(r, ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te)), ctx.verifier, seed=3)
    multi = sum(len(lad) >= 2 for lad in r.ladders.values())
    early = 0                    # tasks accepted on an UNKNOWN before the ladder's last rung
    for t, c in res.calls.groupby("task_id"):
        n_rungs = max(len(lad) for lad in r.ladders.values())
        last = c.sort_values("call_index").iloc[-1]
        if last.verdict == UNKNOWN and res.tasks.at[t, "action"] == "accept" and len(c) < n_rungs:
            early += 1
    if t_acc == 0.0:
        assert multi and r.chosen["n_accept_scored"] > 0 and early > 0
    else:
        assert r.chosen["n_accept_scored"] == 0


# ------------------------------------------------------------------------------------- pool
def test_pool_classifier_never_sees_a_scored_problem(monkeypatch):
    m, ctx, folds = setup()
    seen = []
    orig = R.RescueClassifier.fit

    def spy(self, rows, texts, groups):
        seen.append(set(rows.task_id))
        return orig(self, rows, texts, groups)
    monkeypatch.setattr(R.RescueClassifier, "fit", spy)
    for f in sorted(folds.unique()):
        te = folds.index[folds == f]
        scored = set(ctx.problem_of.reindex(te))
        fctx = ctx.for_fold(scored)
        seen.clear()
        r = RouterV4Pool(pool=m).fit(m.subset(list(folds.index[folds != f])), fctx)
        assert seen and r.chosen["pool_rows"] > 0
        for ids in seen:
            assert not (set(ctx.problem_of.reindex(list(ids))) & scored)
        assert r.chosen["pool_problems_excluded"] == len(te)


def test_pool_equals_v4_ladders_and_table_rule():
    m, ctx, folds = setup()
    tr, te = folds.index[folds != 1], folds.index[folds == 1]
    fctx = ctx.for_fold(set(te))
    a = RouterV4(ESCALATE).fit(m.subset(list(tr)), fctx)
    b = RouterV4Pool(ESCALATE, pool=m).fit(m.subset(list(tr)), fctx)
    assert a.ladders == b.ladders and a.chosen["ladders"] == b.chosen["ladders"]


# -------------------------------------------------------------------------------------- knn
def test_knn_pieces_by_hand():
    E = np.array([[1, 0], [0.9, math.sqrt(1 - 0.81)], [0, 1]])
    A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    m = neighbour_means(E, A, np.array([[1.0, 0.0]]), 2)
    assert m.tolist() == [[1.0, 0.5]]
    assert weight(10, 0.0) == 1.0 and weight(10, 10.0) == 0.5 and weight(10, math.inf) == 0.0
    assert adjusted(np.array([0.5, 0.9]), np.array([1.0, 0.0]), 0.5).tolist() == [0.75, 0.45]
    assert adjusted(np.array([0.9]), np.array([2.0]), 1.0).tolist() == [1.0]


def test_choose_lambda_finds_informative_neighbours_and_prefers_v1_on_noise():
    g = np.random.default_rng(0)
    n = 300
    cluster = np.arange(n) % 2
    E = np.stack([np.where(cluster == 0, 1.0, 0.0), np.where(cluster == 1, 1.0, 0.0)], axis=1)
    E = E + g.normal(0, 0.05, E.shape)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    groups = np.array(["g"] * n)
    A = np.stack([cluster == 0, cluster == 1], axis=1).astype(float)   # who succeeds depends on cluster
    problems = [f"p{i}" for i in range(n)]
    lam, _ = choose_lambda(groups, A, E, np.ones(n, bool), problems)
    assert lam != math.inf
    noise = (g.random((n, 2)) < 0.5).astype(float)
    lam2, _ = choose_lambda(groups, noise, E, np.ones(n, bool), problems)
    assert lam2 == max(LAMBDAS)


def test_knn_with_infinite_lambda_equals_v1(monkeypatch):
    from router.core import knn_residual as K
    m, ctx, folds = setup()
    monkeypatch.setattr(K, "choose_lambda", lambda *a, **k: (math.inf, {}))
    for mode in (ESCALATE, ACCEPT):
        a = run_dev(RouterV1KNN(mode), m, ctx, folds, seed=0)
        b = run_dev(RouterV1(mode=mode), m, ctx, folds, seed=0)
        cols = ["action", "final_model", "accepted", "cost_usd", "n_calls"]
        pd.testing.assert_frame_equal(a[cols], b[cols])


# ---------------------------------------------------------- garbage, true labels, shuffled
@pytest.mark.parametrize("i", range(6))
def test_ignores_scored_tasks_scores_and_costs(i):
    m, ctx, folds = setup()
    b = versions(m)[i]
    g = np.random.default_rng(99)
    te, tr = folds.index[folds == 0], folds.index[folds != 0]
    fctx = ctx.for_fold(set(te))
    sc, co = m.score.copy(), m.cost.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    co.loc[te] = g.random((len(te), len(m.models)))
    z = toy.with_scores(m, sc)
    z.cost.loc[:, :] = co.to_numpy()
    view = lambda mm: ReplayView.from_matrix(mm.subset(list(te)), ctx.content.reindex(te))  # noqa: E731
    a = replay(b.fit(m.subset(list(tr)), fctx), view(m), ctx.verifier, seed=3)
    y = replay(b.fit(m.subset(list(tr)), fctx), view(z), ctx.verifier, seed=3)
    assert _decisions(a) == _decisions(y)


@pytest.mark.parametrize("i", range(6))
def test_never_reads_a_true_label(i, monkeypatch):
    m, ctx, folds = setup()
    b = versions(m)[i]
    base = run_dev(b, m, ctx, folds, seed=0)
    orig = stream.TaskHandle
    monkeypatch.setattr(stream, "TaskHandle", lambda key, content, info: orig(key, content, _Raising()))
    pd.testing.assert_frame_equal(base, run_dev(b, m, ctx, folds, seed=0))


@pytest.mark.parametrize("i", [0, 2, 4])
def test_shuffled_labels_one_sided_toy(i):
    m, ctx, folds = setup(n=150)
    b = versions(m)[i]
    ok = success(m)
    random_expected = float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    gain = run_dev(b, m, ctx, folds, seed=0)["accepted"].mean() - random_expected
    shuffled = [run_dev(b, m, ctx, folds, seed=0, shuffle_seed=s)["accepted"].mean() for s in range(6)]
    assert np.mean(shuffled) - random_expected < 0.08, np.mean(shuffled)
    assert gain > 0.15, gain


@pytest.mark.skipif(not HAVE_X13, reason="route-anything-data not downloaded to external/")
def test_real_dev_garbage_scores_every_candidate():
    from router.experiments.s4_v1 import inputs
    from router.experiments.s5_e2 import context
    from router.sim import stats
    d = inputs()
    m, pool = d["mats"]["headline"], d["mats"]["all_eligible"]
    ctx = replace(context(d, 0), embed=stub_embed)
    folds = stats.dev_folds(m.tasks, 0)
    te, tr = folds.index[folds == 0], folds.index[folds != 0]
    fctx = ctx.for_fold(set(ctx.problem_of.reindex(te)))
    g = np.random.default_rng(5)
    sc = m.score.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    gm = toy.with_scores(m, sc)
    for b in (RouterV4Uacc(), RouterV4Pool(pool=pool), RouterV4Pool(ACCEPT, pool=pool), RouterV1KNN(),
              RouterV1KNN(ACCEPT)):
        a = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(m.subset(list(te)), ctx.content), ctx.verifier, seed=3)
        z = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(gm.subset(list(te)), ctx.content), ctx.verifier, seed=3)
        assert _decisions(a) == _decisions(z), b.name
