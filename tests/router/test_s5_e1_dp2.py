"""E1 helpers and the DP2 evaluator (docs/research/S5_spec.md §5, §6, §12.3), on toy data and toy
numbers only (no DP2 number is computed here)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from router.baselines.common import Context, true_cells
from router.core.policy import RouterV2
from router.experiments import s5_dp2 as D
from router.experiments import s5_e1 as E
from router.settings import DP2_K_GRID
from router.sim import stats

from tests.router.test_core_v2 import toy_setup

MODELS = [f"m{i}" for i in range(8)]


# ------------------------------------------------------------------------------- DP2 evaluator
def _rows(spec):
    """spec(k, model, seed) -> (gap_cmp, saving_cmp, gap_v2, saving_v2, n_differ)."""
    out = []
    for k in DP2_K_GRID:
        for mod in MODELS:
            for seed in range(5):
                g1, s1, g2, s2, nd = spec(k, mod, seed)
                out.append({"population": "headline", "labels": "gt_probes", "arm": "A1", "k": k,
                            "new_model": mod, "seed": seed, "gate_seed": seed == 0, "k_reached": True,
                            "gap_v3_vs_cmp": g1, "saving_v3_vs_cmp": s1, "gap_v3_vs_v2": g2,
                            "saving_v3_vs_v2": s2, "n_tasks_decision_differs_v3_v2": nd,
                            "gap_v3_vs_cmp_lo": g1 - 1, "saving_v3_vs_cmp_lo": s1 - 1,
                            "gap_v3_vs_v2_lo": g2 - 1, "saving_v3_vs_v2_lo": s2 - 1})
    # rows of other arms, pairings and populations must be ignored
    noise = [dict(r, arm="A2", gap_v3_vs_cmp=9, saving_v3_vs_cmp=9, gap_v3_vs_v2=9, saving_v3_vs_v2=9)
             for r in out[:40]]
    noise += [dict(r, labels="verifier", gap_v3_vs_cmp=9, saving_v3_vs_cmp=9) for r in out[:40]]
    return pd.DataFrame(out + noise)


def test_conditions_by_hand():
    assert D.cond_i(-2.0, 0.5) and not D.cond_i(-2.01, 5.0) and not D.cond_i(1.0, 0.0)
    assert D.cond_ii(0.0, 0.3, 4) and D.cond_ii(0.5, 0.0, 1)
    assert not D.cond_ii(0.0, 0.0, 3)             # neither strictly positive
    assert not D.cond_ii(0.5, 0.5, 0)             # the same decisions: not beating
    assert not D.cond_ii(0.5, -0.01, 3)


def test_joint_reading_and_separate_reading():
    def spec(k, mod, seed):
        i = MODELS.index(mod)
        if k == 10:     # 5 meet (i) (m0-m4), 5 meet (ii) (m3-m7): only 2 jointly
            return (0.0, 1.0 if i < 5 else -1.0, 0.5 if i >= 3 else -0.5, 0.1, 3)
        if k == 25:     # 5 jointly
            return (0.0, 1.0, 0.5, 0.1, 3) if i < 5 else (0.0, -1.0, 0.5, 0.1, 3)
        return (-3.0, 1.0, 0.0, 0.0, 0)
    res, models = D.evaluate(_rows(spec))
    assert res["k"][10]["n_meet_i"] == 5 and res["k"][10]["n_meet_ii"] == 5
    assert res["k"][10]["n_count_joint"] == 2 and not res["k"][10]["holds"]
    assert res["k"][10]["separate_reading_holds"]
    assert res["k"][25]["holds"] and res["k"][25]["n_count_joint"] == 5
    assert res["verdict"] == "yes" and res["k_holding"] == [25]
    assert len(models) == 8 * len(DP2_K_GRID)


def test_no_and_not_reached():
    res, _ = D.evaluate(_rows(lambda k, mod, seed: (0.0, 1.0, 0.0, 0.0, 0)))   # v3 == v2 everywhere
    assert res["verdict"] == "no" and all(res["k"][k]["n_meet_ii"] == 0 for k in DP2_K_GRID)
    rows = _rows(lambda k, mod, seed: (0.0, 1.0, 1.0, 1.0, 5))
    rows["k_reached"] = False
    assert D.evaluate(rows)[0]["verdict"] == "not reached"
    rows = _rows(lambda k, mod, seed: (0.0, 1.0, 1.0, 1.0, 5))
    rows.loc[(rows.k == 100) & (rows.new_model == "m0"), "k_reached"] = False
    res, _ = D.evaluate(rows)
    assert not res["k"][100]["reached"] and res["k"][10]["holds"] and res["verdict"] == "yes"


def test_at_threshold_labels_never_change_the_verdict():
    def spec(k, mod, seed):
        return (0.0, 0.05 if seed == 0 else -0.2, 1.0, 1.0, 5)   # (i)'s saving clears by 0.05 only
    res, models = D.evaluate(_rows(spec))
    assert res["verdict"] == "yes"
    assert models.i_saving_at_threshold.all()


# ---------------------------------------------------------------------------------- E1 helpers
def test_one_task_per_problem_and_deterministic():
    tasks = [f"t{i}" for i in range(30)]
    problems = pd.Series([f"p{i // 3}" for i in range(30)], index=tasks)
    a = E.one_task_per_problem(tasks, problems, 0)
    assert len(a) == 10 and not problems.reindex(a).duplicated().any()
    assert list(a) == list(E.one_task_per_problem(tasks, problems, 0))
    assert list(a) != list(E.one_task_per_problem(tasks, problems, 1))


def test_random_probes_nested_and_available_only():
    m, ctx, folds = toy_setup()
    train = m.subset(list(folds.index[folds != 0]))
    p = E.random_probes(train, "mid", E.probe_rng(0, 0, 1, "s5_e1_random"))
    assert set(p) == set(train.tasks[train.available["mid"].astype(bool).to_numpy()])
    assert p == E.random_probes(train, "mid", E.probe_rng(0, 0, 1, "s5_e1_random"))
    assert p != E.random_probes(train, "mid", E.probe_rng(0, 0, 2, "s5_e1_random"))


@pytest.mark.parametrize("k", [1, 10, 25, 100, 10_000])
def test_stratified_probes_spread_and_count(k):
    m, ctx, folds = toy_setup()
    train = m.subset(list(folds.index[folds != 0]))
    b = pd.Series(np.linspace(-2, 2, len(train)), index=train.tasks)
    p = E.stratified_probes(train, "mid", b, k, E.probe_rng(0, 0, 1, "s5_e1_stratified"))
    n_av = int(train.available["mid"].astype(bool).sum())
    assert len(p) == min(k, n_av) and len(set(p)) == len(p)
    if 6 <= k <= n_av:
        g = true_cells(train).reindex(p)
        assert g.value_counts().max() - g.value_counts().min() <= 1


def test_kmatched_given_uses_the_given_probes_and_drops_unknown():
    m, ctx, folds = toy_setup()
    train = m.subset(list(folds.index[folds != 0]))
    probes = list(train.tasks[:6])
    labels = {t: (1.0 if i % 3 == 0 else None if i % 3 == 1 else 0.0) for i, t in enumerate(probes)}
    r = E.KMatchedGiven("mid", probes, labels, probe_usd=0.123).fit(train, ctx)
    assert r.n_probes == 6 and r.probe_usd == 0.123


def test_e1_stream_scores_each_problem_once_and_fixed_k_router():
    m, ctx, folds = toy_setup()
    problems = pd.Series([f"p{i // 2}" for i in range(len(m))], index=m.tasks)
    ctx = replace(ctx, problem_of=problems)
    scored = E.one_task_per_problem(m.tasks, problems, 0)
    parts = []
    for f in sorted(folds.unique()):
        train = m.subset(list(folds.index[folds != f]))
        probes = E.random_probes(train, "mid", E.probe_rng(0, f, 1, "s5_e1_random"))[:10]
        rt = RouterV2("mid", "gt_probes", probe_set=E.as_probe_set(train, probes), frozen=True)
        parts.append(E.run_fold(rt, m, ctx, folds, int(f), scored, 0, M="mid"))
    o = E.concat(parts)
    assert set(o.index) == set(scored)
    assert not problems.reindex(o.index).duplicated().any()
    assert all(p[1]["n_probes"] == 10 for p in parts)


def _kmatched_draw(train, ctx, M, k, labels, n_gt=None):
    """KMatchedDimensionBest's own probe draw and labels, rebuilt from its documented rule (stream
    `probe_draw`, sorted available pool, first `n_gt` in draw order by the ground truth)."""
    from router.baselines.common import success
    from router.sim.verifier import FAIL, PASS
    g = stats.rng(ctx.seed, "probe_draw")
    avail = train.tasks[train.available[M].astype(bool).to_numpy()]
    pool = pd.Index(sorted(avail))
    draw = g.choice(len(avail), size=min(k, len(avail)), replace=False)
    probes = list(pool[np.sort(draw)])
    ok = success(train)[M]
    gt = set(probes) if labels == "ground_truth" else set(pool[draw[:n_gt]]) if n_gt else set()
    lab = {}
    for t in probes:
        if t in gt:
            lab[t] = float(bool(ok.at[t]))
            continue
        v = ctx.verifier.check(t, M).verdict
        lab[t] = 1.0 if v == PASS else 0.0 if v == FAIL else None
    return probes, lab, float(train.cost.loc[probes, M].sum())


@pytest.mark.parametrize("labels,n_gt", [("ground_truth", None), ("verifier", None), ("gt_probes", 4)])
@pytest.mark.parametrize("k", [3, 10, 40])
def test_kmatched_given_reproduces_kmatched_dimension_best(labels, n_gt, k):
    """Given KMatchedDimensionBest's own draw and labels, KMatchedGiven builds the same table,
    fallback and probe cost, and makes the same decision on every scored task (checkpoint 2 review)."""
    from router.baselines.lookup import KMatchedDimensionBest
    from router.sim.stream import ReplayView, replay
    m, ctx, folds = toy_setup()
    n_unknown = 0
    for seed in (0, 3):
        for f in (0, 2):
            train = m.subset(list(folds.index[folds != f]))
            test = m.subset(list(folds.index[folds == f]))
            sctx = replace(ctx, seed=seed)
            ref = KMatchedDimensionBest("mid", k, labels=labels, n_ground_truth=n_gt).fit(train, sctx)
            probes, lab, usd = _kmatched_draw(train, sctx, "mid", k, labels, n_gt)
            n_unknown += sum(v is None for v in lab.values())
            got = E.KMatchedGiven("mid", probes, lab, probe_usd=usd).fit(train, sctx)
            assert got.table == ref.table
            assert got.n_probes == ref.n_probes and got.probe_usd == pytest.approx(ref.probe_usd, abs=0)
            view = ReplayView.from_matrix(test, ctx.content.reindex(test.tasks))
            a = replay(ref, view, ctx.verifier, seed=seed)
            b = replay(got, view, ctx.verifier, seed=seed)
            assert ref.plans == got.plans and len(ref.plans) == len(test)
            pd.testing.assert_frame_equal(a.calls, b.calls)
    if labels == "verifier" and k == 40:
        assert n_unknown > 0          # the UNKNOWN-dropping path is exercised
