"""S5.5 I7: `router_v1_knn`, router v1 plus a per-task kNN memory residual (plan §2, S5.6;
docs/research/S5_5_spec.md §2.6, §9.4).

Fit on the training folds:
1. v1's parts in the same mode: the menu (direct dispatch to each model, then the fixed cascade), the
   shrunk group table a_gj, kappa and the group predictor.
2. A_tj, the 0/1 training outcome of every menu column j on every training task t
   (`common.policy_outcomes`).
3. The residual. For a task x with group g, take the K nearest training tasks by cosine similarity
   of the pinned MiniLM embedding of `content_text` (`ctx.embed`; stable order). m_xj is the mean
   of A_tj over them, and the adjusted acceptance is
   a~_xj = clip(a_gj + w (m_xj - a_gj), 0, 1), with w = K / (K + lambda).
4. K = 10 (S2's kNN). lambda is chosen in every fit from `LAMBDAS` by the out-of-fold Brier score
   over the training tasks and menu columns. The inner folds are grouped by problem; for each
   held-out inner fold, the table and the neighbours come from the other inner folds, with the
   task's true group (O1). Ties go to the larger lambda; infinity is v1.
5. Costs are the group means c_gj (no residual).

At decision time: a task with text and a known predicted group g gets Rule A with v1's margin on
(a~_x, c_g) (`lookup.choose`); otherwise v1's pool row. The router reads only the scored task's text
and its own verdicts (S0.13).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from router.baselines.common import (ACCEPT, ESCALATE, MODES, OUR_DEFINITION, Context, PlanRouter,
                                     policy_outcomes, true_cells)
from router.core import lookup as L
from router.core.difficulty import grouped_folds
from router.core.policy import DEFAULT_MARGIN, RouterV1
from router.data.schema import OutcomeMatrix

K = 10
LAMBDAS = (0.0, 2.5, 10.0, 40.0, math.inf)


def weight(k: int, lam: float) -> float:
    return 0.0 if math.isinf(lam) else k / (k + lam)


def neighbour_means(E_train: np.ndarray, A_train: np.ndarray, E_query: np.ndarray, k: int) -> np.ndarray:
    """Mean of A over each query's k nearest training rows by cosine similarity (unit vectors;
    stable sort, ties to the earlier training row)."""
    sim = E_query @ E_train.T
    nn = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    return A_train[nn].mean(axis=1)


def adjusted(a_g: np.ndarray, m: np.ndarray, w: float) -> np.ndarray:
    return np.clip(a_g + w * (m - a_g), 0.0, 1.0)


def choose_lambda(groups: np.ndarray, A: np.ndarray, E: np.ndarray, has_text: np.ndarray,
                  problems, k: int = K, lambdas=LAMBDAS) -> tuple[float, dict]:
    """The lambda with the lowest out-of-fold Brier score (ties to the larger lambda)."""
    inner = grouped_folds(list(problems))
    brier = {lam: 0.0 for lam in lambdas}
    n_scored = 0
    for f in sorted(set(inner.tolist())):
        tr, te = inner != f, (inner == f) & has_text
        if not te.any():
            continue
        names = sorted(set(groups[tr]))
        S, n = L.group_counts(groups[tr], A[tr], names)
        kappa = L.kappa_from_rho(L.anova_rho(S, n))
        a_hat, p = L.shrink(S, n, kappa)
        idx = {g: i for i, g in enumerate(names)}
        a_g = np.stack([a_hat[idx[g]] if g in idx else p for g in groups[te]])
        trt = tr & has_text
        m = neighbour_means(E[trt], A[trt], E[te], min(k, int(trt.sum())))
        for lam in lambdas:
            brier[lam] += float(((adjusted(a_g, m, weight(k, lam)) - A[te]) ** 2).sum())
        n_scored += int(te.sum())
    best = None
    for lam in sorted(lambdas, reverse=True):          # larger lambda first: ties keep it
        if best is None or brier[lam] < brier[best] - 1e-12:
            best = lam
    return best, {"brier": {str(lam): round(b, 9) for lam, b in brier.items()}, "n_oof": n_scored}


@dataclass
class RouterV1KNN:
    mode: str = ESCALATE
    margin: float = DEFAULT_MARGIN
    k: int = K
    learned: bool = True
    more_information: tuple = ()

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(self.mode)

    @property
    def name(self) -> str:
        base = "router_v1_knn" + ("_accept" if self.mode == ACCEPT else "")
        if self.margin != DEFAULT_MARGIN:
            base += f"_m{self.margin:g}"
        if self.k != K:
            base += f"_k{self.k}"
        return base

    @property
    def definition(self) -> str:
        return (f"{OUR_DEFINITION}: S5.5 spec §9.4; v1 ({self.mode}d no-signal cells, margin "
                f"{self.margin:g}) plus a per-task kNN residual, K = {self.k}, MiniLM embeddings, "
                f"lambda by out-of-fold Brier score")

    def fit(self, train: OutcomeMatrix, ctx: Context):
        if ctx.embed is None:
            raise ValueError("router_v1_knn needs Context.embed")
        v = RouterV1(mode=self.mode, margin=self.margin).fit_parts(train, ctx)
        A, _ = policy_outcomes(train, ctx.verifier, v.pols, verifier_usd=ctx.verifier_usd)
        groups = true_cells(train).to_numpy()
        texts = ctx.content.reindex(list(train.tasks)) if ctx.content is not None else \
            pd.Series(None, index=train.tasks, dtype=object)
        has_text = texts.notna().to_numpy()
        Et = ctx.embed(list(texts[has_text])) if has_text.any() else np.zeros((0, 1))
        E = np.zeros((len(train), Et.shape[1]))
        E[has_text] = Et
        problems = ctx.problem_of.reindex(list(train.tasks)).tolist()
        lam, rec = choose_lambda(groups, A, E, has_text, problems, self.k)
        w = weight(self.k, lam)
        idx = {g: i for i, g in enumerate(v.names)}
        E_tr, A_tr = E[has_text], A[has_text]
        k_eff = min(self.k, int(has_text.sum()))
        pool = v.pool_policy()

        def plan(h):
            g = v.read(h)
            if g is None or g not in idx or h.content_text is None or k_eff == 0 or w == 0.0:
                pol = pool if (g is None or g not in idx) else \
                    v.pols[L.choose(v.a_hat[idx[g]], v.cost[idx[g]], v.n_direct, v.margin)]
            else:
                i = idx[g]
                q = ctx.embed([h.content_text])
                m = neighbour_means(E_tr, A_tr, q, k_eff)[0]
                a = adjusted(v.a_hat[i], m, w)
                pol = v.pols[L.choose(a, v.cost[i], v.n_direct, v.margin)]
            return pol

        router = PlanRouter(plan, self.more_information)
        router.table = {g: v.pols[L.choose(v.a_hat[i], v.cost[i], v.n_direct, v.margin)].name
                        for i, g in enumerate(v.names)}
        router.fallback = pool.name
        router.chosen = {**v.record(), "mode": self.mode, "k": self.k,
                         "lambda": None if math.isinf(lam) else lam, "lambda_inf": math.isinf(lam),
                         "w": round(w, 9), **rec, "n_train_with_text": int(has_text.sum())}
        return router


__all__ = ["RouterV1KNN", "K", "LAMBDAS", "choose_lambda", "neighbour_means", "adjusted", "weight"]
