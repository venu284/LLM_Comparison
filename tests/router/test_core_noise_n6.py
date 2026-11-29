"""The N6 rate level (docs/research/S5_spec.md §1.4, ruled 2026-11-26): Jeffreys pseudo-counts on the
pooled and per-group rates, kappa floored at 10, and undefined rates when the training pool has no
signal cell of one kind (every verdict of that fit updates nothing and is counted as
`rate_undefined`). The first level (`group_shrunk`) is unchanged."""

import math

import numpy as np
import pytest

from router.baselines.common import true_cells
from router.baselines.run import run_dev
from router.core import lookup as L
from router.core import noise as N
from router.core.policy import RouterV2, _update
from router.core.stopping import GroupPosterior
from router.sim.verifier import FAIL, PASS, UNKNOWN

from tests.router.test_core_noise import COUNTS, noisy_setup


def _kappa(x, n):
    return L.kappa_from_rho(L.anova_rho(np.asarray(x, float)[:, None], np.asarray(n, float)))


def test_n6_rates_by_hand():
    s = N.rates_from_counts(COUNTS, N.N6)
    F, R = (10 + 0.5) / (40 + 1), (14 + 0.5) / (60 + 1)
    assert s.pooled == pytest.approx((F, R))
    kf = max(_kappa([1, 9], [10, 30]), 10.0)
    kr = max(_kappa([4, 10], [40, 20]), 10.0)
    assert s.kappa_f == pytest.approx(kf) and s.kappa_r == pytest.approx(kr)
    for g, (xf, nf, xr, ns) in {"g1": (1, 10, 4, 40), "g2": (9, 30, 10, 20)}.items():
        f = F if math.isinf(kf) else (xf + 0.5 + kf * F) / (nf + 1 + kf)
        r = R if math.isinf(kr) else (xr + 0.5 + kr * R) / (ns + 1 + kr)
        assert s.by_group[g] == pytest.approx((f, r))
    assert s.by_group["g3"] == pytest.approx((F, R))        # no signal cell: the pooled rates
    assert s.rates("unseen") == pytest.approx((F, R))


def test_n6_floors_kappa_at_ten_and_keeps_infinity():
    pure = {"a": {"n_s": 10, "x_r": 0, "n_f": 10, "x_f": 0},
            "b": {"n_s": 10, "x_r": 10, "n_f": 10, "x_f": 10}}
    assert N.rates_from_counts(pure).kappa_f == 0.0              # the first level: no floor
    s = N.rates_from_counts(pure, N.N6)
    assert s.kappa_f == 10.0 and s.kappa_r == 10.0
    F = 10.5 / 21
    assert s.by_group["a"][0] == pytest.approx((0.5 + 10 * F) / 21)
    same = {"a": {"n_s": 50, "x_r": 5, "n_f": 50, "x_f": 5},
            "b": {"n_s": 50, "x_r": 5, "n_f": 50, "x_f": 5}}
    s = N.rates_from_counts(same, N.N6)
    assert math.isinf(s.kappa_f) and s.by_group["a"] == pytest.approx(s.pooled)


def test_n6_humaneval_one_of_one_false_pass_is_no_longer_one():
    """The change log's case: a group with x_f = n_f = 1 (f = 1.0 and uninformative before)."""
    c = {"humaneval": {"n_s": 80, "x_r": 0, "n_f": 1, "x_f": 1},
         "lcb": {"n_s": 200, "x_r": 1, "n_f": 30, "x_f": 0},
         "hex": {"n_s": 120, "x_r": 2, "n_f": 5, "x_f": 0}}
    assert N.rates_from_counts(c).by_group["humaneval"][0] > 0.5
    f, r = N.rates_from_counts(c, N.N6).by_group["humaneval"]
    assert 0.0 < f < 0.25 and N.informative(f, r)


@pytest.mark.parametrize("missing", ["n_f", "n_s"])
def test_n6_rates_undefined_when_a_kind_has_no_signal_cell(missing):
    c = {"a": {"n_s": 30, "x_r": 2, "n_f": 4, "x_f": 0}, "b": {"n_s": 20, "x_r": 1, "n_f": 3, "x_f": 1}}
    for g in c:
        c[g][missing] = 0
        c[g]["x_f" if missing == "n_f" else "x_r"] = 0
    old = N.rates_from_counts(c)                       # the first level: the missing rate is 0
    assert old.defined and 0.0 in old.pooled
    s = N.rates_from_counts(c, N.N6)
    assert not s.defined and s.rates("a") is None and s.rates("unseen") is None
    rec = s.record()
    assert rec["pooled"] is None and rec["groups"]["a"]["false_pass"] is None
    post = GroupPosterior.from_known([0.3, 0.6, 0.5])
    for v in (PASS, FAIL, UNKNOWN):
        assert not _update(post, v, s, "a")
    assert post.n_rate_undefined == 2 and post.n_uninformative == 0
    assert post.n_exact == post.n_noisy == 0
    p2 = GroupPosterior.from_known([0.3, 0.6, 0.5])
    _update(p2, PASS, N.rates_from_counts({"a": COUNTS["g3"]}, "group_shrunk"), "a")
    assert p2.n_uninformative == 1 and p2.n_rate_undefined == 0   # the first level, as built


def test_n6_router_name_and_rates_level():
    assert RouterV2("mid", "verifier", noise=N.N6).name == "router_v2_noisy_n6_verifier"
    assert RouterV2("mid", noise=N.N6).name == "router_v2_noisy_n6_gt_probes"
    m, ctx, folds, _ = noisy_setup()
    o = run_dev(RouterV2("mid", "verifier", noise=N.N6), m, ctx, folds, seed=0)
    for f in o.attrs["fits"]:
        vr = f["chosen"]["verifier_rates"]
        assert vr["level"] == N.N6
        assert vr["kappa_f_inf"] or vr["kappa_f"] >= 10.0
        assert vr["kappa_r_inf"] or vr["kappa_r"] >= 10.0
        assert all("n_rate_undefined" in g for g in f["chosen"]["groups"].values())


def test_n6_reads_only_the_known_models_training_cells():
    m, ctx, folds, _ = noisy_setup()
    tr = folds.index[folds != 0]
    known = m.subset(list(tr)).without("mid")
    a = N.fit_verifier_rates(known, ctx.verifier, N.N6)
    assert set(a.counts) == set(true_cells(known))
    assert a.record() == N.fit_verifier_rates(known, ctx.verifier, N.N6).record()
