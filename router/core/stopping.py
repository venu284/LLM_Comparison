"""The posterior a new model's per-group stopping rule reads, for router v2 without the S4.3 ability
model (plan S4.2 [M4.2]; CLAIMS S0.13; `docs/research/S4_spec.md` §4, §4.1, P8 (a)).

Per (new model, group): a Beta(alpha, beta) posterior on the new model's pass rate.
- Prior mean = the pool prior mu_g: the mean of the known models' shrunk acceptance in the group
  (R11: never theta = 0). Prior strength from the method-of-moments spread of those known-model
  rates: s = mu (1 - mu) / v - 1, floored at `MIN_STRENGTH`; v = 0 gives `MAX_STRENGTH`; mu is
  clipped to [`MU_CLIP`, 1 - `MU_CLIP`].
- PASS adds 1 to alpha, FAIL adds 1 to beta. UNKNOWN never updates (S0.13).
- The SD on the logit scale is exact for a Beta variable: Var[logit p] = psi1(alpha) + psi1(beta)
  (psi1 the trigamma function). The group's offset from the fixed pool mean has the same SD. Stop
  when it is <= `STOP_POSTERIOR_SD` (0.5).

Noisy verdicts (S5 spec §1.5, N4 (a)): `update(verdict, false_pass=f, false_reject=r)` with f or r
above 0 multiplies the posterior by the affine likelihood (1 - r) p + f (1 - p) (PASS) or
r p + (1 - f)(1 - p) (FAIL). The posterior stays exact as a mixture of Betas,
sum_j w_j Beta(alpha + j, beta + n - j), j = the latent true passes among the n noisy verdicts;
the polynomial coefficients are kept in log space. Mean and logit SD are exact mixture moments.
With f = r = 0 the update is the exact one above, bit for bit. A verdict with 1 - r - f <= 0
carries no information and updates nothing (counted in `n_uninformative`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import betaln, polygamma

from router.settings import STOP_POSTERIOR_SD
from router.sim.verifier import FAIL, PASS

MIN_STRENGTH = 1.0
MAX_STRENGTH = 1e6
MU_CLIP = 1e-3


def prior_from_known(rates) -> tuple[float, float]:
    """(alpha, beta) of the Beta prior from the known models' rates in one group."""
    r = np.asarray(rates, dtype=float)
    mu = float(np.clip(r.mean(), MU_CLIP, 1 - MU_CLIP))
    v = float(r.var())
    s = MAX_STRENGTH if v <= 0 else max(mu * (1 - mu) / v - 1.0, MIN_STRENGTH)
    s = min(s, MAX_STRENGTH)
    return mu * s, (1 - mu) * s


def logit_sd(alpha: float, beta: float) -> float:
    return math.sqrt(float(polygamma(1, alpha) + polygamma(1, beta)))


@dataclass
class GroupPosterior:
    """`alpha`, `beta`: the prior plus the exact outcomes. With noisy verdicts the posterior is the
    Beta mixture over `log_c` (coefficients of p^j (1 - p)^(n - j), j = 0..n); `alpha` and `beta`
    stay the exact part, and `expected_alpha` / `expected_beta` add the expected latent counts."""
    alpha: float
    beta: float
    prior_mean: float = float("nan")
    prior_strength: float = float("nan")
    log_c: np.ndarray | None = None
    n_exact: int = 0
    n_noisy: int = 0
    n_uninformative: int = 0
    n_rate_undefined: int = 0      # verdicts skipped because the fit's rates are undefined (N6)

    @classmethod
    def from_known(cls, rates) -> "GroupPosterior":
        a, b = prior_from_known(rates)
        return cls(a, b, a / (a + b), a + b)

    def update(self, verdict: str, false_pass: float = 0.0, false_reject: float = 0.0) -> bool:
        """PASS/FAIL update the posterior; UNKNOWN (or anything else) does not. Rates of 0 give the
        exact update; otherwise the noisy one (S5 spec §1.5). Returns whether it updated."""
        if verdict not in (PASS, FAIL):
            return False
        if false_pass == 0.0 and false_reject == 0.0:
            if verdict == PASS:
                self.alpha += 1.0
            else:
                self.beta += 1.0
            self.n_exact += 1
            return True
        if not 0.0 <= false_pass <= 1.0 or not 0.0 <= false_reject <= 1.0:
            raise ValueError((false_pass, false_reject))
        if 1.0 - false_reject - false_pass <= 0.0:
            self.n_uninformative += 1
            return False
        up, stay = ((1.0 - false_reject, false_pass) if verdict == PASS
                    else (false_reject, 1.0 - false_pass))
        c = np.zeros(1) if self.log_c is None else self.log_c
        with np.errstate(divide="ignore"):
            lu, ls = math.log(up) if up > 0 else -math.inf, math.log(stay) if stay > 0 else -math.inf
        new = np.full(len(c) + 1, -math.inf)
        new[1:] = c + lu                          # a latent true pass: p^(j+1)
        new[:-1] = np.logaddexp(new[:-1], c + ls)  # a latent true fail: (1 - p)^(n + 1 - j)
        self.log_c = new - new[np.isfinite(new)].max()
        self.n_noisy += 1
        return True

    def components(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(weights, alphas, betas) of the mixture; one component without noisy verdicts."""
        if self.log_c is None:
            return np.ones(1), np.array([self.alpha]), np.array([self.beta])
        n = len(self.log_c) - 1
        j = np.arange(n + 1, dtype=float)
        a, b = self.alpha + j, self.beta + n - j
        lw = self.log_c + betaln(a, b)
        w = np.exp(lw - lw[np.isfinite(lw)].max())
        return w / w.sum(), a, b

    @property
    def expected_alpha(self) -> float:
        w, a, _ = self.components()
        return float((w * a).sum())

    @property
    def expected_beta(self) -> float:
        w, _, b = self.components()
        return float((w * b).sum())

    @property
    def mean(self) -> float:
        if self.log_c is None:
            return self.alpha / (self.alpha + self.beta)
        w, a, b = self.components()
        return float((w * a / (a + b)).sum())

    @property
    def sd(self) -> float:
        if self.log_c is None:
            return logit_sd(self.alpha, self.beta)
        w, a, b = self.components()
        m = polygamma(0, a) - polygamma(0, b)
        mbar = float((w * m).sum())
        var = float((w * (polygamma(1, a) + polygamma(1, b))).sum() + (w * (m - mbar) ** 2).sum())
        return math.sqrt(var)

    def stop(self, tol: float = STOP_POSTERIOR_SD) -> bool:
        return self.sd <= tol
