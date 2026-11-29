"""The per-fold selection rule SR2 (CLAIMS S0.6, O7; docs/research/S5_5_spec.md §4, §9.5) and its
eligibility test, which K5 (d) also uses (§9.6).

For each outer fold, the rule sees only the pooled inner out-of-fold scores: every task of the four
inner folds, scored once by each candidate and by the two comparators of the S0.3 gate (the best
single model and CellBest-pred), each fitted inside the same inner training sets.

- **Quantities.** Per candidate x: acceptance A_x (points, S0.1) and cost per task C_x (S0.2); the
  paired gaps A_x - A_bs and A_x - A_cb.
- **Eligibility.** The lower bound of the 95% percentile interval (`CI_LEVEL`) of each gap is
  >= -2 - 1e-9 (S0.3's -2, judged on CI lower bounds as CLAIMS §1.1 judges the gate).
- **The bootstrap.** A cluster bootstrap over the inner tasks' problems, `N_BOOT` resamples. One
  matrix of resample weights per (seed, key), from `stats.rng(seed, "s7_select_boot", key)`, with
  the key the outer fold (or 100 for K5 (d)). The same weights serve every candidate and both
  comparators, so adding a candidate cannot move another candidate's interval.
- **Choice.** The eligible candidate with the lowest C_x. Ties (|C_x - C_min| <= 1e-9 x C_min) go to
  the higher A_x, then the manifest order, then the name.
- **Fallback (a).** If no candidate is eligible: the highest A_x, ties to the lower C_x, then the
  manifest order, then the name. The record flags it.

A score frame has one row per task (index = task id) with columns `accepted` (bool or 0/1) and
`cost_usd`. Nothing here reads a task outside the frames it is given.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from router.settings import CI_LEVEL, N_BOOT
from router.sim import stats

STREAM = "s7_select_boot"
THRESHOLD = -2.0               # S0.3 (a) and (c): acceptance gap of at least -2 points
TOL = 1e-9
REFERENCES = ("best_single", "cellbest_pred")
K5_KEY = 100                   # the keep rule's key (§9.6); outer folds use their index


def resample_weights(problems: pd.Series, seed: int, key: int,
                     n_boot: int = N_BOOT) -> np.ndarray:
    """(n_boot x n_tasks) weights in the order of `problems` (task -> problem id): each resample
    draws problems with replacement and gives every task its problem's draw count. Problems are
    coded in sorted order, so the weights do not depend on the task order of the frame."""
    if problems.isna().any():
        raise ValueError("every task needs a problem id")
    uniq = np.array(sorted(problems.unique()))
    codes = np.searchsorted(uniq, problems.to_numpy())
    k = len(uniq)
    g = stats.rng(seed, STREAM, key)
    counts = np.stack([np.bincount(g.integers(0, k, k), minlength=k) for _ in range(n_boot)])
    return counts[:, codes].astype(float)


def _acc(frame: pd.DataFrame, tasks: pd.Index) -> np.ndarray:
    return frame.loc[tasks, "accepted"].to_numpy(float)


def evaluate(scores: Mapping[str, pd.DataFrame], refs: Mapping[str, pd.DataFrame],
             problems: pd.Series, seed: int, key: int, order: Sequence[str] | None = None,
             n_boot: int = N_BOOT) -> pd.DataFrame:
    """One row per candidate: order, acceptance, cost per task (m$), both gaps with their lower
    bounds, and eligibility."""
    missing = [r for r in REFERENCES if r not in refs]
    if missing:
        raise KeyError(f"SR2 needs the references {missing}")
    if not scores:
        raise ValueError("no candidates")
    tasks = pd.Index(sorted(problems.index))
    for name, f in {**scores, **{r: refs[r] for r in REFERENCES}}.items():
        if set(f.index) != set(tasks):
            raise ValueError(f"{name} does not score exactly the tasks of `problems`")
    W = resample_weights(problems.loc[tasks], seed, key, n_boot)
    wsum = W.sum(axis=1)
    tail = (1 - CI_LEVEL) / 2 * 100
    ref_acc = {r: _acc(refs[r], tasks) for r in REFERENCES}
    order = list(scores) if order is None else list(order)
    if set(order) != set(scores) or len(order) != len(scores):
        raise ValueError("`order` must list every candidate once")
    rows = []
    for name in order:
        a = _acc(scores[name], tasks)
        r = {"candidate": name, "order": order.index(name), "n_tasks": len(tasks),
             "acceptance": 100.0 * float(a.mean()),
             "cost_musd_per_task": 1e3 * float(scores[name].loc[tasks, "cost_usd"].mean())}
        ok = True
        for tag, ra in (("bs", ref_acc["best_single"]), ("cb", ref_acc["cellbest_pred"])):
            d = a - ra
            draws = 100.0 * (W @ d) / wsum
            lo = float(np.nanpercentile(draws, tail))
            r[f"gap_{tag}"] = 100.0 * float(d.mean())
            r[f"gap_{tag}_lo"] = lo
            ok &= lo >= THRESHOLD - TOL
        r["eligible"] = bool(ok)
        rows.append(r)
    return pd.DataFrame(rows)


def choose(table: pd.DataFrame) -> tuple[str, bool]:
    """(chosen name, fallback) from `evaluate`'s table."""
    el = table[table.eligible]
    if len(el):
        cmin = float(el.cost_musd_per_task.min())
        tied = el[(el.cost_musd_per_task - cmin).abs() <= TOL * max(abs(cmin), 1e-300)]
        best = tied.sort_values(["acceptance", "order", "candidate"],
                                ascending=[False, True, True]).iloc[0]
        return str(best.candidate), False
    best = table.sort_values(["acceptance", "cost_musd_per_task", "order", "candidate"],
                             ascending=[False, True, True, True]).iloc[0]
    return str(best.candidate), True


def sr2(inner: Mapping[str, pd.DataFrame], refs: Mapping[str, pd.DataFrame], info: dict,
        order: Sequence[str] | None = None) -> tuple[str, dict]:
    """SR2 for one outer fold: `inner` and `refs` map names to pooled inner scores, `info` carries
    `seed`, `outer_fold` and `problems` (task -> problem id of the inner tasks)."""
    table = evaluate(inner, refs, info["problems"], info["seed"], int(info["outer_fold"]), order)
    name, fallback = choose(table)
    return name, {"rule": "SR2", "chosen": name, "fallback": fallback,
                  "n_eligible": int(table.eligible.sum()), "table": table}


def make_rule(order: Sequence[str]):
    """The rule `stats.cross_fit` calls, with the manifest's order fixed."""
    order = list(order)

    def rule(inner, refs, info):
        return sr2(inner, refs, info, order)
    rule.order = order
    return rule


def cheapest_eligible(table: pd.DataFrame, members: Sequence[str]) -> pd.Series | None:
    """K5 (d): a family's cheapest eligible point (ties as SR2), or None."""
    sub = table[table.candidate.isin(list(members)) & table.eligible]
    if not len(sub):
        return None
    name, _ = choose(sub)
    return sub[sub.candidate == name].iloc[0]


def strictly_cheaper(c_new: float, c_ref: float) -> bool:
    """K5 (d): C_cand < C_v1 x (1 - 1e-9)."""
    return c_new < c_ref * (1 - TOL)


__all__ = ["STREAM", "THRESHOLD", "TOL", "REFERENCES", "K5_KEY", "resample_weights", "evaluate",
           "choose", "sr2", "make_rule", "cheapest_eligible", "strictly_cheaper"]
