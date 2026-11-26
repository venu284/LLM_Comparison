"""Verifier error rates for noise-aware posterior updates (plan §2 item 3, S4.2;
`docs/research/S5_spec.md` §1.3, §1.4; CLAIMS S0.5, S0.11, S0.13).

Two rates per group (S5 spec §1.3, N1 (a)): on cells where the verifier ran,
f = P(PASS | the output fails) (false pass) and r = P(FAIL | the output passes) (false reject).

`fit_verifier_rates(train, verifier, level)` estimates them from the training matrix it is given:
the caller passes the **known models' training folds only** (router v2 passes `train.without(M)`),
so the new model's cells and every scored task are absent (S0.5, S0.6). Counts per training group
(the training tasks' true S1.1 family, `true_cells`), over the available cells with a verifier run:
n_s successes (S0.1) with x_r FAILs among them, n_f failures with x_f PASSes among them.

Levels (S5 spec §1.4, N2):
- "pooled": every group uses F = sum x_f / sum n_f and R = sum x_r / sum n_s;
- "group_raw": x_f / n_f and x_r / n_s, the pooled rate where a denominator is 0;
- "group_shrunk" (rec.): (x + kappa * pooled) / (n + kappa) per rate, kappa from the ANOVA
  estimator of the intra-class correlation over the groups with signal cells
  (`core.lookup.anova_rho` on one column, `kappa_from_rho`); kappa = inf pools every group.

A group with no signal cell, or one not seen in training, takes the pooled rates. With no signal
cell in the whole pool the rates are undefined (`defined` is False) and `rates()` returns None:
every verdict then updates nothing (S5 spec §1.4).

`informative(f, r)`: a verdict carries information only when 1 - r - f > 0 (S5 spec §1.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from router.baselines.common import success, true_cells, verdicts
from router.core import lookup as L
from router.sim.verifier import FAIL, PASS

LEVELS = ("pooled", "group_raw", "group_shrunk")
EXACT = (0.0, 0.0)


def informative(false_pass: float, false_reject: float) -> bool:
    """Whether a verdict under these rates can move the posterior in the right direction."""
    return 1.0 - false_reject - false_pass > 0.0


@dataclass
class VerifierRates:
    level: str
    pooled: tuple | None                 # (F, R), None when no signal cell exists
    by_group: dict = field(default_factory=dict)    # group -> (f, r)
    counts: dict = field(default_factory=dict)      # group -> {n_s, x_r, n_f, x_f}
    kappa_f: float = math.nan
    kappa_r: float = math.nan

    @property
    def defined(self) -> bool:
        return self.pooled is not None

    def rates(self, group) -> tuple | None:
        """(false_pass, false_reject) for a group; the pooled rates for an unseen group; None when
        no rate is defined."""
        if not self.defined:
            return None
        return self.by_group.get(group, self.pooled)

    def record(self) -> dict:
        k = lambda x: None if math.isinf(x) or math.isnan(x) else round(float(x), 6)   # noqa: E731
        return {"level": self.level,
                "pooled": None if self.pooled is None else [round(float(v), 6) for v in self.pooled],
                "kappa_f": k(self.kappa_f), "kappa_f_inf": math.isinf(self.kappa_f),
                "kappa_r": k(self.kappa_r), "kappa_r_inf": math.isinf(self.kappa_r),
                "groups": {g: {**self.counts[g], "false_pass": round(float(self.by_group[g][0]), 6),
                               "false_reject": round(float(self.by_group[g][1]), 6)}
                           for g in sorted(self.counts)}}


def group_error_counts(train, verifier) -> dict:
    """{group: {n_s, x_r, n_f, x_f}} over the available cells of `train` with a verifier run."""
    v, ran = verdicts(train, verifier)
    ok = success(train)
    grp = true_cells(train)
    out = {}
    for g in sorted(set(grp)):
        ts = grp.index[(grp == g).to_numpy()]
        r, o, vv = ran.loc[ts].to_numpy(), ok.loc[ts].to_numpy(), v.loc[ts].to_numpy()
        out[g] = {"n_s": int((r & o).sum()), "x_r": int((r & o & (vv == FAIL)).sum()),
                  "n_f": int((r & ~o).sum()), "x_f": int((r & ~o & (vv == PASS)).sum())}
    return out


def _shrunk(x: np.ndarray, n: np.ndarray, pooled: float) -> tuple[np.ndarray, float]:
    """Per-group rate shrunk toward `pooled` with kappa from the ANOVA estimator (groups with
    n = 0 are ignored by the estimator and take the pooled rate)."""
    kappa = L.kappa_from_rho(L.anova_rho(x[:, None], n))
    out = np.full(len(n), pooled)
    if not math.isinf(kappa):
        seen = n > 0
        out[seen] = (x[seen] + kappa * pooled) / (n[seen] + kappa)
    return out, kappa


def rates_from_counts(counts: dict, level: str = "group_shrunk") -> VerifierRates:
    if level not in LEVELS:
        raise ValueError(level)
    names = sorted(counts)
    n_s = np.array([counts[g]["n_s"] for g in names], dtype=float)
    x_r = np.array([counts[g]["x_r"] for g in names], dtype=float)
    n_f = np.array([counts[g]["n_f"] for g in names], dtype=float)
    x_f = np.array([counts[g]["x_f"] for g in names], dtype=float)
    if n_s.sum() == 0 and n_f.sum() == 0:
        return VerifierRates(level, None, {}, counts)
    # A pool with signal cells of one kind only: the missing rate cannot be estimated and is 0.
    F = float(x_f.sum() / n_f.sum()) if n_f.sum() > 0 else 0.0
    R = float(x_r.sum() / n_s.sum()) if n_s.sum() > 0 else 0.0
    kf = kr = math.nan
    if level == "pooled":
        f, r = np.full(len(names), F), np.full(len(names), R)
    elif level == "group_raw":
        f = np.where(n_f > 0, x_f / np.maximum(n_f, 1), F)
        r = np.where(n_s > 0, x_r / np.maximum(n_s, 1), R)
    else:
        f, kf = _shrunk(x_f, n_f, F)
        r, kr = _shrunk(x_r, n_s, R)
    return VerifierRates(level, (F, R), {g: (float(f[i]), float(r[i])) for i, g in enumerate(names)},
                         counts, kf, kr)


def fit_verifier_rates(train, verifier, level: str = "group_shrunk") -> VerifierRates:
    """The rates from `train` (the known models' training folds; the caller drops the new model)."""
    return rates_from_counts(group_error_counts(train, verifier), level)


__all__ = ["VerifierRates", "fit_verifier_rates", "rates_from_counts", "group_error_counts",
           "informative", "LEVELS", "EXACT"]
