"""Noise-aware posterior updates (docs/research/S5_spec.md §1; plan §2 item 3, S4.2): the verifier
rate fit, v2's Beta-mixture update, the Fisher-scoring Laplace update, and router v2 with noisy
verdicts (zero rates reproduce the S4 router, ground-truth probes stay exact, the rates read only
the known models' training cells, the S2 garbage and one-sided shuffled-label checks)."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit

from router.baselines.common import Context, success, true_cells
from router.baselines.run import run_dev, shuffled_check_fails, shuffled_mean_interval
from router.core import noise as N
from router.core import policy as P
from router.core.ability import AbilityParams, NewModelPosterior
from router.core.policy import RouterV2
from router.core.stopping import GroupPosterior
from router.sim import toy
from router.sim.stream import ReplayView, replay
from router.sim.verifier import FAIL, PASS, UNKNOWN, ReplayVerifier

from tests.router.test_core_v2 import HAVE_X13, WORDS, _decisions, _fit_fold, real_dev


# --------------------------------------------------------------------------- v2 Beta mixture
def _grid_moments(a0, b0, seq):
    """Mean of p and mean / SD of logit p by numerical integration on a logit grid."""
    u = np.linspace(-40, 40, 400_001)
    p = expit(u)
    lp, lq = -np.logaddexp(0, -u), -np.logaddexp(0, u)        # log p, log (1 - p), stable
    logd = a0 * lp + b0 * lq                                  # density in u: p^a0 (1-p)^b0
    with np.errstate(divide="ignore"):
        for v, f, r in seq:
            x, y = (1 - r, f) if v == PASS else (r, 1 - f)
            logd = logd + np.logaddexp(np.log(x) + lp, np.log(y) + lq)
    d = np.exp(logd - logd.max())
    z = np.trapezoid(d, u)
    mp = np.trapezoid(d * p, u) / z
    mu = np.trapezoid(d * u, u) / z
    sd = math.sqrt(np.trapezoid(d * (u - mu) ** 2, u) / z)
    return mp, sd


def test_mixture_hand_example():
    g = GroupPosterior(1.0, 1.0)
    assert g.update(PASS, 0.1, 0.2)
    w, a, b = g.components()
    np.testing.assert_allclose(w, [0.05 / 0.45, 0.4 / 0.45])
    np.testing.assert_array_equal(a, [1.0, 2.0])
    np.testing.assert_array_equal(b, [2.0, 1.0])
    exact = (0.1 / 2 + 0.7 / 3) / (0.1 + 0.7 / 2)          # ∫ p (0.1 + 0.7 p) / ∫ (0.1 + 0.7 p)
    assert g.mean == pytest.approx(exact, abs=1e-14)
    assert g.mean == pytest.approx(0.6296, abs=1e-4)
    assert g.n_noisy == 1 and g.n_exact == 0


@pytest.mark.parametrize("a0,b0,seq", [
    (1.0, 1.0, [(PASS, 0.1, 0.2)]),
    (2.0, 3.0, [(PASS, 0.1, 0.2), (FAIL, 0.1, 0.2), (PASS, 0.0, 0.0), (PASS, 0.05, 0.3)]),
    (0.7, 4.5, [(FAIL, 0.02, 0.6), (FAIL, 0.02, 0.6), (PASS, 0.02, 0.6), (FAIL, 0.0, 0.0)]),
    (30.0, 12.0, [(PASS, 0.15, 0.27)] * 3 + [(FAIL, 0.15, 0.27)] * 2),
])
def test_mixture_mean_and_logit_sd_match_numerical_integration(a0, b0, seq):
    g = GroupPosterior(a0, b0)
    for v, f, r in seq:
        g.update(v, f, r)
    # the integrand uses the exponents a0 - 1, b0 - 1 times the Jacobian p (1 - p): p^a0 (1 - p)^b0
    mp, sd = _grid_moments(a0, b0, seq)
    assert g.mean == pytest.approx(mp, abs=1e-8)
    assert g.sd == pytest.approx(sd, abs=1e-6)


def test_zero_rates_reproduce_the_exact_update_bit_for_bit():
    seq = [PASS, FAIL, UNKNOWN, PASS, PASS, FAIL]
    a, b = GroupPosterior.from_known([0.2, 0.5, 0.7]), GroupPosterior.from_known([0.2, 0.5, 0.7])
    for v in seq:
        assert a.update(v) == b.update(v, 0.0, 0.0)
    assert (a.alpha, a.beta, a.mean, a.sd) == (b.alpha, b.beta, b.mean, b.sd)
    assert (a.expected_alpha, a.expected_beta) == (a.alpha, a.beta)
    assert b.log_c is None and b.n_noisy == 0


def test_unknown_and_uninformative_verdicts_update_nothing():
    g = GroupPosterior(2.0, 2.0)
    assert not g.update(UNKNOWN, 0.1, 0.2)
    assert not g.update(PASS, 0.4, 0.6)                 # 1 - r - f = 0
    assert not g.update(FAIL, 0.29, 0.83)               # reversed (bcb_ds-like)
    assert (g.alpha, g.beta, g.log_c, g.n_uninformative) == (2.0, 2.0, None, 2)
    with pytest.raises(ValueError):
        g.update(PASS, -0.1, 0.0)


def test_noisy_verdict_moves_the_posterior_less_than_an_exact_one():
    e, n = GroupPosterior(3.0, 3.0), GroupPosterior(3.0, 3.0)
    e.update(PASS)
    n.update(PASS, 0.1, 0.2)
    assert 0.5 < n.mean < e.mean
    assert n.sd > e.sd


# --------------------------------------------------------------------------------- rate fit
COUNTS = {"g1": {"n_s": 40, "x_r": 4, "n_f": 10, "x_f": 1},
          "g2": {"n_s": 20, "x_r": 10, "n_f": 30, "x_f": 9},
          "g3": {"n_s": 0, "x_r": 0, "n_f": 0, "x_f": 0}}


def test_rates_pooled_raw_and_shrunk_by_hand():
    F, R = 10 / 40, 14 / 60
    p = N.rates_from_counts(COUNTS, "pooled")
    assert p.pooled == pytest.approx((F, R)) and p.by_group["g1"] == pytest.approx((F, R))
    r = N.rates_from_counts(COUNTS, "group_raw")
    assert r.by_group["g1"] == pytest.approx((0.1, 0.1))
    assert r.by_group["g2"] == pytest.approx((0.3, 0.5))
    assert r.by_group["g3"] == pytest.approx((F, R))      # no signal cell: pooled
    s = N.rates_from_counts(COUNTS, "group_shrunk")
    # kappa by the ANOVA estimator on the two groups with cells, per rate
    for key, (x, n), pooled in (("f", ((1, 9), (10, 30)), F), ("r", ((4, 10), (40, 20)), R)):
        x, n = np.array(x, float), np.array(n, float)
        Nt, G = n.sum(), 2
        n0 = (Nt - (n ** 2).sum() / Nt) / (G - 1)
        rr = x / n
        msb = (n * (rr - pooled) ** 2).sum() / (G - 1)
        msw = (n * rr * (1 - rr)).sum() / (Nt - G)
        rho = (msb - msw) / (msb + (n0 - 1) * msw)
        kappa = (1 - rho) / rho if 0 < rho < 1 else (math.inf if rho <= 0 else 0.0)
        got = s.kappa_f if key == "f" else s.kappa_r
        assert got == pytest.approx(kappa)
        idx = 0 if key == "f" else 1
        for i, gname in enumerate(("g1", "g2")):
            want = pooled if math.isinf(kappa) else (x[i] + kappa * pooled) / (n[i] + kappa)
            assert s.by_group[gname][idx] == pytest.approx(want)
    assert s.rates("unseen") == s.pooled and s.by_group["g3"] == pytest.approx((F, R))


def test_rates_kappa_inf_and_zero():
    same = {"a": {"n_s": 50, "x_r": 5, "n_f": 50, "x_f": 5}, "b": {"n_s": 50, "x_r": 5, "n_f": 50, "x_f": 5}}
    s = N.rates_from_counts(same)
    assert math.isinf(s.kappa_f) and math.isinf(s.kappa_r)
    assert s.by_group["a"] == pytest.approx(s.pooled)
    pure = {"a": {"n_s": 10, "x_r": 0, "n_f": 10, "x_f": 0}, "b": {"n_s": 10, "x_r": 10, "n_f": 10, "x_f": 10}}
    s = N.rates_from_counts(pure)
    assert s.kappa_f == 0.0 and s.kappa_r == 0.0
    assert s.by_group["a"] == (0.0, 0.0) and s.by_group["b"] == (1.0, 1.0)


def test_rates_undefined_without_signal_cells():
    s = N.rates_from_counts({"a": COUNTS["g3"]})
    assert not s.defined and s.rates("a") is None


def test_informative():
    assert N.informative(0.1, 0.2) and not N.informative(0.5, 0.5) and not N.informative(0.29, 0.83)


# --------------------------------------------------------------------- Laplace (ability) update
def _params_1pl(sd_delta=1.2):
    return AbilityParams("1pl", ["a", "b"], ["q1"], ["all"], np.zeros(1, dtype=int), np.zeros(1),
                         np.array([-0.3, 0.3]), np.zeros((2, 1)), np.zeros(1), 0.0, 2.0, sd_delta,
                         np.array([1.0]))


def _params_hier():
    return AbilityParams("hier", ["a", "b", "c"], ["q1", "q2"], ["g1", "g2"], np.array([0, 1]),
                         np.array([0.4, -0.8]), np.array([-0.5, 0.1, 0.4]), np.zeros((3, 2)),
                         np.zeros(2), 0.6, 1.0, 0.45, np.array([10.0, 12.0]))


EVIDENCE = [("g1", 0.2, PASS), ("g2", -0.4, FAIL), ("g1", 1.1, PASS), ("g2", 0.0, PASS)]


def test_laplace_zero_rates_reproduce_the_exact_posterior():
    a, b = NewModelPosterior(_params_hier()), NewModelPosterior(_params_hier())
    for g, q, v in EVIDENCE:
        a.update(g, q, v)
        b.update(g, q, v, 0.0, 0.0)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.cov, b.cov)
    c = NewModelPosterior(_params_hier())                   # the noisy path in the limit
    for g, q, v in EVIDENCE:
        c.update(g, q, v, 1e-13, 1e-13)
    np.testing.assert_allclose(c.mean, a.mean, atol=1e-10)
    np.testing.assert_allclose(c.cov, a.cov, atol=1e-10)


def test_laplace_noisy_pass_moves_less_and_shrinks_the_sd_less():
    e, n, p0 = (NewModelPosterior(_params_hier()) for _ in range(3))
    e.update("g1", 0.0, PASS)
    n.update("g1", 0.0, PASS, 0.15, 0.27)
    m0, s0 = p0.offset("g1")
    me, se = e.offset("g1")
    mn, sn = n.offset("g1")
    assert m0 < mn < me
    assert se < sn < s0


def test_laplace_covariance_stays_positive_definite_and_unknown_is_ignored():
    n = NewModelPosterior(_params_hier())
    g = np.random.default_rng(0)
    for i in range(40):
        n.update(("g1", "g2")[i % 2], float(g.normal()), (PASS, FAIL)[i % 3 == 0], 0.2, 0.1)
    assert np.all(np.linalg.eigvalsh(n.cov) > 0)
    before = n.mean.copy()
    assert not n.update("g1", 0.0, UNKNOWN, 0.2, 0.1)
    assert not n.update("g1", 0.0, PASS, 0.5, 0.6)
    assert n.n_uninformative == 1
    np.testing.assert_array_equal(n.mean, before)


def test_laplace_noisy_map_matches_a_one_dimensional_optimum():
    pr = _params_1pl()
    obs = [(0.5, PASS, 0.1, 0.3), (-0.2, FAIL, 0.1, 0.3), (1.0, PASS, 0.05, 0.2), (0.3, PASS, 0.1, 0.3)]
    n = NewModelPosterior(pr)
    for b, v, f, r in obs:
        n.update("all", b, v, f, r)
    m0, sd0 = pr.delta_pool, pr.sd_delta

    def neg(d):
        lp = -0.5 * ((d - m0) / sd0) ** 2
        for b, v, f, r in obs:
            q = f + (1 - r - f) * expit(d - b)
            lp += math.log(q if v == PASS else 1 - q)
        return -lp
    opt = minimize_scalar(neg, bounds=(-10, 10), method="bounded", options={"xatol": 1e-10})
    assert n.mean[0] == pytest.approx(opt.x, abs=1e-6)
    # covariance: inverse of the expected information plus the prior precision at the MAP
    info = 1 / sd0 ** 2
    for b, v, f, r in obs:
        s = expit(n.mean[0] - b) * (1 - expit(n.mean[0] - b))
        q = f + (1 - r - f) * expit(n.mean[0] - b)
        info += ((1 - r - f) * s) ** 2 / (q * (1 - q))
    assert n.cov[0, 0] == pytest.approx(1 / info, rel=1e-9)


# ------------------------------------------------------------------------- router v2, noisy
def noisy_setup(n=300, seed=7, fp=0.1, fr=0.2):
    """A toy matrix whose verdicts follow the truth with known error rates (every third task has
    visible tests; the rest are UNKNOWN)."""
    m = toy.matrix(n=n, seed=seed)
    ok = success(m)
    g = np.random.default_rng(seed + 1)
    rows = []
    for i, t in enumerate(m.tasks):
        for mdl in m.models:
            empty = not bool(m.available.at[t, mdl])
            signal = (i % 3 == 0) and not empty
            if empty:
                obs = None
            elif not signal:
                obs = UNKNOWN
            else:
                u = g.random()
                obs = (FAIL if u < fr else PASS) if ok.at[t, mdl] else (PASS if u < fp else FAIL)
            rows.append({"task_id": t, "model": mdl, "observation": obs, "signal": signal,
                         "unavailable": empty})
    content = pd.Series({t: f"{WORDS[m.family[t]]} n{i % 10} id {t}" for i, t in enumerate(m.tasks)})
    ctx = Context(ReplayVerifier(pd.DataFrame(rows)), content=content,
                  problem_of=pd.Series(m.tasks, index=m.tasks))
    folds = pd.Series([i % 5 for i in range(len(m))], index=m.tasks)
    return m, ctx, folds, pd.DataFrame(rows)


def test_noisy_v2_names_and_default():
    assert RouterV2("mid").noise == "exact" and RouterV2("mid").name == "router_v2_gt_probes"
    assert RouterV2("mid", "verifier", noise="group_shrunk").name == "router_v2_noisy_verifier"
    assert RouterV2("mid", noise="pooled").name == "router_v2_noisy_pooled_gt_probes"
    with pytest.raises(ValueError):
        RouterV2("mid", noise="per_model")


@pytest.mark.parametrize("labels", ["gt_probes", "verifier"])
def test_noisy_v2_with_zero_rates_is_the_exact_router(labels, monkeypatch):
    m, ctx, folds, _ = noisy_setup()
    exact = run_dev(RouterV2("mid", labels), m, ctx, folds, seed=0)
    zero = lambda train, verifier, level: N.VerifierRates(          # noqa: E731
        level, (0.0, 0.0), {g: (0.0, 0.0) for g in sorted(set(true_cells(train)))}, {})
    monkeypatch.setattr(P, "fit_verifier_rates", zero)
    z = run_dev(RouterV2("mid", labels, noise="group_shrunk"), m, ctx, folds, seed=0)
    pd.testing.assert_frame_equal(exact, z)
    for fe, fz in zip(exact.attrs["fits"], z.attrs["fits"]):
        ge, gz = fe["chosen"]["groups"], fz["chosen"]["groups"]
        assert ge == gz


def test_noisy_v2_ground_truth_probes_stay_exact_and_verifier_probes_are_noisy():
    m, ctx, folds, _ = noisy_setup()
    for labels in ("gt_probes", "verifier"):
        r, _, train, _ = _fit_fold(RouterV2("mid", labels, noise="group_shrunk"), m, ctx, folds)
        assert r.chosen["verifier_rates"]["level"] == "group_shrunk"
        if labels == "gt_probes":         # after the stream: exploration verdicts are the noisy ones
            assert sum(p.n_noisy for p in r.post.values()) > 0
            assert all(p.n_exact == r.k[g]["probe"] for g, p in r.post.items())
        r2 = RouterV2("mid", labels, noise="group_shrunk").fit(train, ctx)
        for g, post in r2.post.items():   # right after fit: only the probes
            if labels == "gt_probes":
                assert post.n_noisy == 0 and post.n_exact == r2.k[g]["probe"]
            else:
                assert post.n_exact == 0 and post.n_noisy + post.n_uninformative <= r2.k[g]["probe"]
        if labels == "verifier":
            assert sum(p.n_noisy for p in r2.post.values()) > 0


def test_noisy_v2_rates_read_only_the_known_models_training_cells():
    """Garbling the new model's training verdicts and scores, and the scored fold's verdicts and
    scores for every model, leaves the fitted rates unchanged (S0.5, S0.6)."""
    m, ctx, folds, table = noisy_setup()
    te = set(folds.index[folds == 0])
    rec = lambda c, mm: _fit_fold(RouterV2("mid", "verifier", noise="group_shrunk"), mm, c, folds)[0] \
        .chosen["verifier_rates"]                                    # noqa: E731
    base = rec(ctx, m)
    t2 = table.copy()
    flip = {PASS: FAIL, FAIL: PASS}
    sel = ((t2.model == "mid") | t2.task_id.isin(te)) & t2.observation.isin([PASS, FAIL])
    t2.loc[sel, "observation"] = t2.loc[sel, "observation"].map(flip)
    sc = m.score.copy()
    sc["mid"] = 1.0 - sc["mid"]
    sc.loc[list(te)] = 1.0 - sc.loc[list(te)]
    g = toy.with_scores(m, sc)
    c2 = Context(ReplayVerifier(t2), content=ctx.content, problem_of=ctx.problem_of)
    assert rec(c2, g) == base
    t3 = table.copy()                         # a known model's training verdicts do move them
    s3 = (t3.model == "strong") & ~t3.task_id.isin(te) & t3.observation.isin([PASS, FAIL])
    t3.loc[s3, "observation"] = t3.loc[s3, "observation"].map(flip)
    assert rec(Context(ReplayVerifier(t3), content=ctx.content, problem_of=ctx.problem_of), m) != base


def test_noisy_v2_ignores_scored_tasks_scores_and_costs():
    m, ctx, folds, _ = noisy_setup()
    b = RouterV2("strong", "verifier", noise="group_shrunk")
    te = folds.index[folds == 0]
    g = np.random.default_rng(99)
    sc, cost = m.score.copy(), m.cost.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    cost.loc[te] = g.random((len(te), len(m.models)))
    gm = toy.with_scores(m, sc)
    gm.cost.loc[:, :] = cost.to_numpy()
    tr = folds.index[folds != 0]
    a = replay(b.fit(m.subset(list(tr)), ctx), ReplayView.from_matrix(m.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    z = replay(b.fit(gm.subset(list(tr)), ctx), ReplayView.from_matrix(gm.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    assert _decisions(a) == _decisions(z)


@pytest.mark.skipif(not HAVE_X13, reason="route-anything-data not downloaded to external/")
@pytest.mark.parametrize("labels", ["gt_probes", "verifier"])
def test_real_dev_noisy_v2_garbage_scores_and_shuffled_labels(labels):
    """As the S4 test for v2, on `router_v2_noisy`: headline development split, new model Opus."""
    from router.baselines.run import default_baselines
    from router.experiments.s2_baselines import N_SHUFFLES
    from router.sim import metrics, stats
    m, ctx, folds = real_dev()
    b = RouterV2("claude-opus-4-6", labels, noise="group_shrunk")
    g = np.random.default_rng(5)
    te = folds.index[folds == 0]
    sc = m.score.copy()
    sc.loc[te] = g.random((len(te), len(m.models)))
    gm = toy.with_scores(m, sc)
    tr = folds.index[folds != 0]
    a = replay(b.fit(m.subset(list(tr)), ctx), ReplayView.from_matrix(m.subset(list(te)), ctx.content), ctx.verifier, seed=3)
    z = replay(b.fit(m.subset(list(tr)), ctx), ReplayView.from_matrix(gm.subset(list(te)), ctx.content), ctx.verifier, seed=3)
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
