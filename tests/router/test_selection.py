"""SR2, the per-fold selection rule (docs/research/S5_5_spec.md §4, §9.5), its eligibility test (K5 (d),
§9.6), `stats.rng`'s key, and `stats.cross_fit`'s references and development mode. Toy scores only."""

import zlib

import numpy as np
import pandas as pd
import pytest

from router.data import splits as S
from router.settings import N_FOLDS, N_INNER_FOLDS
from router.sim import selection as SEL
from router.sim import stats

from tests.router.test_sim_stats import toy_tables


def _frame(acc, cost, tasks):
    return pd.DataFrame({"accepted": np.asarray(acc, bool), "cost_usd": np.asarray(cost, float)},
                        index=pd.Index(tasks))


def _setup(n_problems=60, seed=0):
    g = np.random.default_rng(seed)
    tasks = [f"t{i}" for i in range(n_problems * 2)]
    problems = pd.Series([f"p{i // 2}" for i in range(len(tasks))], index=tasks)
    base = g.random(len(tasks)) < 0.8
    refs = {"best_single": _frame(base, np.full(len(tasks), 10.0), tasks),
            "cellbest_pred": _frame(base, np.full(len(tasks), 9.0), tasks)}
    return tasks, problems, base, refs, g


def _flip(base, n):
    """Accepted as `base` with the first n accepted tasks turned to not accepted."""
    a = base.copy()
    a[np.flatnonzero(a)[:n]] = False
    return a


def test_rng_key_is_an_extra_seed_entry_and_leaves_streams_unchanged():
    a = stats.rng(3, "s7_select_boot", 2).random(4)
    b = np.random.default_rng(np.random.SeedSequence([3, 46, 2])).random(4)
    assert np.array_equal(a, b)
    assert np.array_equal(stats.rng(3, "probe_draw").random(3),
                          np.random.default_rng(np.random.SeedSequence([3, 3])).random(3))
    assert not np.array_equal(stats.rng(3, "s7_select_boot", 1).random(4), a)
    with pytest.raises(ValueError):
        stats.rng(0, "s7_select_boot", -1)


def test_weights_are_whole_problems_keyed_and_order_free():
    tasks, problems, *_ = _setup()
    W = SEL.resample_weights(problems, 0, 1, n_boot=50)
    assert W.shape == (50, len(tasks))
    assert (W[:, 0::2] == W[:, 1::2]).all()                    # both tasks of a problem share a count
    assert np.allclose(W.sum(axis=1), len(tasks))               # k problems drawn, two tasks each
    assert np.array_equal(W, SEL.resample_weights(problems, 0, 1, n_boot=50))
    assert not np.array_equal(W, SEL.resample_weights(problems, 0, 2, n_boot=50))
    rev = problems.iloc[::-1]
    assert np.array_equal(SEL.resample_weights(rev, 0, 1, n_boot=50)[:, ::-1], W)


def test_eligibility_on_lower_bounds():
    tasks, problems, base, refs, _ = _setup()
    sc = {"same": _frame(base, np.full(len(tasks), 5.0), tasks),
          "worse": _frame(_flip(base, 12), np.full(len(tasks), 1.0), tasks)}   # -10 points
    t = SEL.evaluate(sc, refs, problems, 0, 0)
    t = t.set_index("candidate")
    assert t.loc["same", "eligible"] and not t.loc["worse", "eligible"]
    assert t.loc["worse", "gap_bs"] == pytest.approx(-10.0)
    assert t.loc["worse", "gap_bs_lo"] < t.loc["worse", "gap_bs"]
    # a point gap above -2 whose lower bound is below -2 is not eligible (the gate's CI form)
    near = {"near": _frame(_flip(base, 2), np.full(len(tasks), 1.0), tasks)}       # point -1.67
    tn = SEL.evaluate(near, refs, problems, 0, 0).iloc[0]
    assert tn.gap_bs > -2 and tn.gap_bs_lo < -2 and not tn.eligible


def test_choice_cheapest_eligible_ties_and_fallback():
    tasks, problems, base, refs, _ = _setup()
    n = len(tasks)
    sc = {"b": _frame(base, np.full(n, 5.0), tasks), "a": _frame(base, np.full(n, 5.0), tasks),
          "c": _frame(base, np.full(n, 7.0), tasks), "cheap_bad": _frame(_flip(base, 30), np.ones(n), tasks)}
    name, rec = SEL.sr2(sc, refs, {"seed": 0, "outer_fold": 0, "problems": problems}, order=["b", "a", "c", "cheap_bad"])
    assert name == "b" and not rec["fallback"]                 # cost tie, acceptance tie: manifest order
    name, _ = SEL.sr2(sc, refs, {"seed": 0, "outer_fold": 0, "problems": problems}, order=["a", "b", "c", "cheap_bad"])
    assert name == "a"
    better = {**sc, "b": _frame(np.ones(n, bool), np.full(n, 5.0), tasks)}
    name, _ = SEL.sr2(better, refs, {"seed": 0, "outer_fold": 0, "problems": problems}, order=["a", "b", "c", "cheap_bad"])
    assert name == "b"                                         # cost tie: higher acceptance
    # name breaks the last tie when the order is the same position ... order is unique, so check choose
    t = pd.DataFrame({"candidate": ["y", "x"], "order": [0, 0], "acceptance": [80.0, 80.0],
                      "cost_musd_per_task": [1.0, 1.0], "eligible": [True, True]})
    assert SEL.choose(t) == ("x", False)
    bad = {"p": _frame(_flip(base, 20), np.full(n, 2.0), tasks), "q": _frame(_flip(base, 25), np.ones(n), tasks)}
    name, rec = SEL.sr2(bad, refs, {"seed": 0, "outer_fold": 0, "problems": problems})
    assert name == "p" and rec["fallback"] and rec["n_eligible"] == 0       # highest acceptance


def test_adding_a_candidate_does_not_move_another_interval():
    tasks, problems, base, refs, _ = _setup()
    n = len(tasks)
    one = {"x": _frame(_flip(base, 3), np.ones(n), tasks)}
    two = {**one, "y": _frame(base, np.full(n, 2.0), tasks)}
    a = SEL.evaluate(one, refs, problems, 1, 3).set_index("candidate").loc["x"]
    b = SEL.evaluate(two, refs, problems, 1, 3).set_index("candidate").loc["x"]
    assert a.gap_bs_lo == b.gap_bs_lo and a.gap_cb_lo == b.gap_cb_lo


def test_rule_reads_only_the_frames_it_is_given():
    tasks, problems, base, refs, _ = _setup()
    n = len(tasks)
    sc = {"x": _frame(base, np.ones(n), tasks)}
    with pytest.raises(ValueError, match="exactly the tasks"):
        SEL.evaluate({"x": _frame(base[:-2], np.ones(n - 2), tasks[:-2])}, refs, problems, 0, 0)
    with pytest.raises(KeyError):
        SEL.evaluate(sc, {"best_single": refs["best_single"]}, problems, 0, 0)
    extra = {"x": sc["x"].assign(score=np.random.default_rng(1).random(n), truth=True)}
    pd.testing.assert_frame_equal(SEL.evaluate(sc, refs, problems, 0, 0),
                                  SEL.evaluate(extra, refs, problems, 0, 0))


def test_k5_helpers():
    t = pd.DataFrame({"candidate": ["v1_a", "v1_b", "c_a"], "order": [0, 1, 2],
                      "acceptance": [80.0, 81.0, 80.0], "cost_musd_per_task": [5.0, 4.0, 3.0],
                      "eligible": [True, True, False]})
    assert SEL.cheapest_eligible(t, ["v1_a", "v1_b"]).candidate == "v1_b"
    assert SEL.cheapest_eligible(t, ["c_a"]) is None
    assert SEL.strictly_cheaper(3.9, 4.0) and not SEL.strictly_cheaper(4.0, 4.0)
    assert not SEL.strictly_cheaper(4.0 * (1 - 1e-12), 4.0)


# ----------------------------------------------------------------- cross_fit with references
class Toy:
    """A candidate whose acceptance on a task is a fixed function of the task, at a fixed cost."""
    log = []

    def __init__(self, name, p_drop, cost):
        self.name, self.p_drop, self.cost = name, p_drop, cost

    def fit(self, train):
        trained = frozenset(train)
        me = self

        class F:
            def score(self, tasks):
                Toy.log.append((me.name, trained, frozenset(tasks)))
                acc = [(zlib.crc32(t.encode()) % 1000) / 1000 >= me.p_drop for t in tasks]
                return pd.DataFrame({"accepted": acc, "cost_usd": me.cost}, index=pd.Index(tasks))
        return F()


def test_cross_fit_with_references_runs_sr2_on_inner_folds_only():
    problems, splits = toy_tables(n_problems=60, tasks_per=2)
    Toy.log = []
    cands = [Toy("cheap_bad", 0.5, 1.0), Toy("ok", 0.1, 3.0), Toy("dear", 0.1, 6.0)]
    refs = [Toy("best_single", 0.1, 8.0), Toy("cellbest_pred", 0.1, 7.0)]
    rule = SEL.make_rule([c.name for c in cands])
    res = stats.cross_fit(problems.task_id, cands, rule, seed=0, problems=problems, splits=splits,
                          references=refs)
    assert set(res.selected.values()) == {"ok"}
    assert set(res.selection) == set(range(N_FOLDS))
    assert all(not r["fallback"] for r in res.selection.values())
    assert set(res.reference_scores.reference) == {"best_single", "cellbest_pred"}
    assert len(res.reference_scores) == 2 * len(problems)
    pid = problems.set_index("task_id").problem_id
    fold = S.task_splits(problems, splits).set_index("task_id")[S.fold_column(0)]
    for k, rec in res.selection.items():
        held = set(pid[fold == k])
        assert rec["table"].n_tasks.iloc[0] == int((fold != k).sum())   # inner tasks only
        for f in res.fits:
            if f["outer_fold"] == k:
                assert not (f["train_problems"] & held)
                if f["stage"] == "inner":
                    assert not (f["scored_problems"] & held)
    inner_refs = [f for f in res.fits if f["stage"] == "inner" and f.get("reference")]
    assert len(inner_refs) == N_FOLDS * N_INNER_FOLDS * 2
    for name, trained, scored in Toy.log:
        assert not ({pid[t] for t in trained} & {pid[t] for t in scored})


def test_cross_fit_never_selects_a_reference():
    problems, splits = toy_tables(n_problems=30, tasks_per=1)
    with pytest.raises(ValueError, match="unknown candidate"):
        stats.cross_fit(problems.task_id, [Toy("a", 0.1, 1.0)], lambda i, r, info: "best_single",
                        problems=problems, splits=splits,
                        references=[Toy("best_single", 0.1, 2.0), Toy("cellbest_pred", 0.1, 2.0)])
    with pytest.raises(ValueError, match="distinct"):
        stats.cross_fit(problems.task_id, [Toy("best_single", 0.1, 1.0)], lambda i, r, info: "best_single",
                        problems=problems, splits=splits,
                        references=[Toy("best_single", 0.1, 2.0)])


def test_cross_fit_dev_mode_uses_dev_folds_and_refuses_evaluation_tasks():
    t = S.task_splits()
    dev = t[t.split == S.DEV].task_id.iloc[:150]
    res = stats.cross_fit(dev, [Toy("a", 0.1, 1.0)], lambda inner: "a", seed=2, dev=True)
    assert res.dev and res.frozen_tag is None
    folds = stats.dev_folds(dev, 2)
    assert (res.scores.outer_fold.reindex(dev) == folds).all()
    ev = t[t.split == S.EVAL].task_id.iloc[:5]
    with pytest.raises(stats.EvaluationPopulationRefused):
        stats.cross_fit(list(dev) + list(ev), [Toy("a", 0.1, 1.0)], lambda inner: "a", dev=True)
    with pytest.raises(ValueError, match="no frozen tag"):
        stats.cross_fit(dev, [Toy("a", 0.1, 1.0)], lambda inner: "a", dev=True, frozen=True, tag="x")
    # without dev mode, development tasks have no outer fold
    with pytest.raises(ValueError, match="outer fold"):
        stats.cross_fit(dev, [Toy("a", 0.1, 1.0)], lambda inner: "a")
