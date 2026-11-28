"""Router v3 (docs/research/S5_spec.md §2, §12.1): v2's onboarding with the hierarchical ability
model. k = 0 equivalence, exact probes, the evidence counts, the S4.6 guard, the cache, the fixed-k
mode of E1, and the S2 garbage, true-label and one-sided shuffled-label checks."""

import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from router.baselines.common import success
from router.baselines.run import run_dev, shuffled_check_fails, shuffled_mean_interval
from router.core import noise as N
from router.core.ability import NewModelPosterior
from router.core.guards import TransductiveFitError
from router.core.policy import FIXED, RouterV1, RouterV2
from router.core.v3 import EVIDENCE, RouterV3, observe
from router.sim import stream, toy
from router.sim.stream import ReplayView, replay
from router.sim.verifier import FAIL, PASS, UNKNOWN

from tests.router.test_core_noise import _params_hier, noisy_setup
from tests.router.test_core_v2 import HAVE_X13, _decisions, _Raising, real_dev, toy_setup


def stub_embed(texts):
    """Deterministic 16-dimensional vectors from the text (no model needed)."""
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode()).digest()
        v = np.frombuffer(h[:16], dtype=np.uint8).astype(float) - 127.5
        words = t.split()
        v[0] += 40.0 * (words[0] == "predict")     # the family wording moves the difficulty
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def toy(n=200):
    m, ctx, folds = toy_setup(n=n)
    return m, replace(ctx, embed=stub_embed), folds


def noisy():
    m, ctx, folds, rows = noisy_setup()
    return m, replace(ctx, embed=stub_embed), folds


COLS = ["action", "final_model", "accepted", "cost_usd", "n_calls"]


def test_names():
    assert RouterV3("mid").name == "router_v3_gt_probes"
    assert RouterV3("mid", "verifier", predictive="pavg").name == "router_v3_pavg_verifier"
    assert RouterV3("mid", cap=10).name == "router_v3_gt_probes_cap10"
    assert RouterV3("mid", probe_set={}).name.endswith("_fixedk")
    assert RouterV3("mid").noise == N.N6
    with pytest.raises(ValueError):
        RouterV3("mid", predictive="mode")


@pytest.mark.parametrize("labels", ["gt_probes", "verifier"])
def test_cap_zero_is_v1_without_the_new_model(labels):
    m, ctx, folds = toy()
    for M in m.models:
        a = run_dev(RouterV3(M, labels, cap=0), m, ctx, folds, seed=0)
        b = run_dev(RouterV1(), m.without(M), ctx, folds, seed=0)
        pd.testing.assert_frame_equal(a[COLS], b[COLS])


def test_ground_truth_probes_are_exact_and_verifier_probes_noisy():
    m, ctx, folds = noisy()
    tr = folds.index[folds != 0]
    train = m.subset(list(tr))
    gt = RouterV3("mid", "gt_probes").fit(train, replace(ctx, exclude_problems=frozenset(
        folds.index[folds == 0])))
    assert sum(c["n_updates_exact"] for c in gt.counts.values()) == gt.n_probes
    assert sum(c["n_updates_noisy"] for c in gt.counts.values()) == 0
    vr = RouterV3("mid", "verifier").fit(train, replace(ctx, exclude_problems=frozenset(
        folds.index[folds == 0])))
    c = {k: sum(x[k] for x in vr.counts.values()) for k in EVIDENCE}
    assert c["n_updates_noisy"] > 0
    assert c["n_updates_exact"] + c["n_updates_noisy"] + c["n_uninformative"] \
        + c["n_rate_undefined"] <= vr.n_probes


def test_observe_counts_unknown_uninformative_and_undefined():
    post = NewModelPosterior(_params_hier())
    counts = dict.fromkeys(EVIDENCE, 0)
    defined = N.rates_from_counts({"g1": {"n_s": 10, "x_r": 9, "n_f": 10, "x_f": 9},
                                   "g2": {"n_s": 10, "x_r": 9, "n_f": 10, "x_f": 9}}, "group_raw")
    assert not observe(post, "g1", 0.0, UNKNOWN, defined, counts)
    assert not observe(post, "g1", 0.0, PASS, defined, counts)            # 1 - r - f <= 0
    undefined = N.rates_from_counts({"g1": {"n_s": 10, "x_r": 1, "n_f": 0, "x_f": 0}}, N.N6)
    assert not observe(post, "g1", 0.0, FAIL, undefined, counts)
    assert observe(post, "g1", 0.0, PASS, None, counts)
    assert counts == {"n_updates_exact": 1, "n_updates_noisy": 0, "n_uninformative": 1,
                      "n_rate_undefined": 1}
    assert len(post.obs) == 1


def test_guard_refuses_a_training_task_of_a_scored_problem():
    m, ctx, folds = toy()
    tr = folds.index[folds != 0]
    bad = replace(ctx, exclude_problems=frozenset([tr[0]]))      # problem id = task id here
    with pytest.raises(TransductiveFitError):
        RouterV3(m.models[0]).fit(m.subset(list(tr)), bad)


def test_cache_equals_no_cache():
    m, ctx, folds = toy()
    cache = {}
    for labels in ("gt_probes", "verifier"):
        a = run_dev(RouterV3("mid", labels), m, ctx, folds, seed=0)
        b = run_dev(RouterV3("mid", labels, cache=cache), m, ctx, folds, seed=0)
        c = run_dev(RouterV3("mid", labels, cache=cache), m, ctx, folds, seed=0)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(a, c)
        assert [f["chosen"]["groups"] for f in a.attrs["fits"]] == \
            [f["chosen"]["groups"] for f in c.attrs["fits"]]
    assert len(cache) == 5


@pytest.mark.parametrize("make", [RouterV2, RouterV3])
def test_fixed_k_mode_uses_the_given_probes_and_never_updates(make):
    m, ctx, folds = toy()
    tr = folds.index[folds != 0]
    train = m.subset(list(tr))
    fctx = replace(ctx, exclude_problems=frozenset(folds.index[folds == 0]))
    from router.baselines.common import true_cells
    groups = true_cells(train)
    probes = {}
    for t in list(train.tasks[:12]):
        probes.setdefault(groups[t], []).append(t)
    kw = {"noise": N.N6} if make is RouterV2 else {}
    r = make("mid", "gt_probes", probe_set=probes, frozen=True, **kw).fit(train, fctx)
    assert r.n_probes == 12 and set(r.state.values()) == {FIXED}
    before = r._report_groups()
    te = folds.index[folds == 0]
    res = replay(r, ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te)), ctx.verifier, seed=3)
    after = r._report_groups()
    for g in before:
        assert after[g]["k_explore"] == 0
        for key in ("alpha", "beta", "offset_mean", "offset_sd", "n_updates_exact", "n_updates_noisy"):
            if key in before[g]:
                assert before[g][key] == after[g][key]
    plan_calls = sum(after[g]["k_plan_verified"] + after[g]["k_plan_unverified"] for g in after)
    assert plan_calls == int((res.calls.model == "mid").sum())


def test_v3_ignores_scored_tasks_scores_and_costs():
    m, ctx, folds = toy()
    g = np.random.default_rng(99)
    te, tr = folds.index[folds == 0], folds.index[folds != 0]
    fctx = replace(ctx, exclude_problems=frozenset(te))
    for labels in ("gt_probes", "verifier"):
        b = RouterV3("mid", labels)
        sc, co = m.score.copy(), m.cost.copy()
        sc.loc[te] = g.random((len(te), len(m.models)))
        co.loc[te] = g.random((len(te), len(m.models)))
        z = toy_with(m, sc, co)
        view_a = ReplayView.from_matrix(m.subset(list(te)), ctx.content.reindex(te))
        view_z = ReplayView.from_matrix(z.subset(list(te)), ctx.content.reindex(te))
        a = replay(b.fit(m.subset(list(tr)), fctx), view_a, ctx.verifier, seed=3)
        y = replay(b.fit(m.subset(list(tr)), fctx), view_z, ctx.verifier, seed=3)
        assert _decisions(a) == _decisions(y)


def toy_with(m, sc, co):
    from router.sim import toy as T
    z = T.with_scores(m, sc)
    z.cost.loc[:, :] = co.to_numpy()
    return z


@pytest.mark.parametrize("labels", ["gt_probes", "verifier"])
def test_v3_never_reads_a_true_label(labels, monkeypatch):
    m, ctx, folds = toy()
    b = RouterV3("mid", labels)
    base = run_dev(b, m, ctx, folds, seed=0)
    orig = stream.TaskHandle
    monkeypatch.setattr(stream, "TaskHandle", lambda key, content, info: orig(key, content, _Raising()))
    pd.testing.assert_frame_equal(base, run_dev(b, m, ctx, folds, seed=0))


@pytest.mark.parametrize("labels", ["gt_probes", "verifier"])
def test_v3_shuffled_labels_one_sided_toy(labels):
    b = RouterV3("mid", labels)
    m, ctx, folds = toy(n=150)
    ok = success(m)
    random_expected = float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    gain = run_dev(b, m, ctx, folds, seed=0)["accepted"].mean() - random_expected
    shuffled = [run_dev(b, m, ctx, folds, seed=0, shuffle_seed=s)["accepted"].mean() for s in range(10)]
    assert np.mean(shuffled) - random_expected < 0.08, np.mean(shuffled)
    assert gain > 0.15, gain


@pytest.mark.skipif(not HAVE_X13, reason="route-anything-data not downloaded to external/")
@pytest.mark.parametrize("labels", ["gt_probes", "verifier"])
def test_real_dev_v3_garbage_scores_and_shuffled_labels(labels):
    """As the S4 test for v2, on router v3: headline development split, new model Opus."""
    from router.baselines.run import default_baselines
    from router.experiments.s2_baselines import N_SHUFFLES
    from router.sim import metrics, stats
    m, ctx, folds = real_dev()
    b = RouterV3("claude-opus-4-6", labels, cache={})
    g = np.random.default_rng(5)
    te, tr = folds.index[folds == 0], folds.index[folds != 0]
    fctx = replace(ctx, exclude_problems=frozenset(ctx.problem_of.reindex(te)))
    sc = m.score.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    gm = toy_with(m, sc, m.cost.copy())
    a = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(m.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    z = replay(b.fit(m.subset(list(tr)), fctx), ReplayView.from_matrix(gm.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    assert _decisions(a) == _decisions(z)
    rnd = run_dev(next(x for x in default_baselines(m.models) if x.name == "random"), m, ctx, folds, seed=0)
    o = run_dev(b, m, ctx, folds, seed=0)
    f = metrics.paired_frame(o, rnd, ("b", "r"))
    iv = stats.bootstrap(f, stats.mean_diff("accepted_b", "accepted_r"),
                         clusters=ctx.problem_of.reindex(f.index), n_boot=300)
    assert iv.lo > 0, iv
    ok = success(m)
    random_expected = 100 * float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    accs = [metrics.acceptance(run_dev(b, m, ctx, folds, seed=0, shuffle_seed=k)) for k in range(N_SHUFFLES)]
    mean, lo, hi = shuffled_mean_interval(accs)
    assert not shuffled_check_fails(lo, random_expected), (random_expected, (mean, lo, hi))
