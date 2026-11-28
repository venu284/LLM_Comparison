"""Router v3: router v2 with the hierarchical ability model (plan §2 build order; S5 spec §2 and
§12.1; rulings V1 (a), V2 (a), N6; CLAIMS S0.13, R11).

Fitted per fold on the known models' training folds (the new model M's outcomes enter only through
its probes, S0.5):
- v1's parts without M (`RouterV1().fit_parts`), the menu and the cascade, unchanged;
- `ability.fit(kind="hier")` on the known models' S0.1 outcomes, groups = the training tasks' true
  S1.1 families (the label space of the group predictor, as v1);
- `difficulty.fit` on the fitted b and the training tasks' `content_text`; a scored task's b̂ comes
  only from it (S4.6);
- the verifier error rates at the ruled level (`noise.N6`).
`RouterV3.fit` calls `guards.check_non_transductive` on the training tasks against the scored
fold's tasks before anything is fitted (and `ability.fit` and `difficulty.fit` call it again).

M's posterior is `ability.NewModelPosterior` over (delta, gamma_1..G). Evidence: a probe on its
training task's true group and fitted b; an exploration call or verified plan call on the scored
task's predicted group and b̂ (the mean training b of that group when the task has no text).
Ground-truth probes are exact; verifier verdicts are noisy under the fitted rates (S5 spec §1.6);
UNKNOWN never updates; a verdict with 1 - r - f <= 0 or with undefined rates updates nothing and is
counted.

M enters group g's menu at a_g(M) = mean over g's training tasks q of sigmoid(mu_g + m - b_q), m the
posterior mean of delta + gamma_g (V1 (a), plug-in); `predictive="pavg"` uses the probit-averaged
sigmoid((mu_g + m - b_q) / sqrt(1 + pi v / 8)), v the offset's posterior variance (the logged
variant). A group stops exploring when the offset SD sqrt(Var(delta + gamma_g)) <= 0.5; delta is
shared, so after every update every group is checked and every group not out of budget re-enters M.
A group out of budget enters M once at the k = 0 value (delta at the pool, gamma = 0). Everything
else (probes from stream 21 under S0.13's limits, every tenth request explored, the call cap, the
menu rule, k = 0 equivalence) is router v2's machinery (`policy._V2Router`).

`probe_set` / `frozen` (E1 A1/A2, S5 spec §12.3): the given probes, no exploration, no in-stream
update.

`cache` (optional, experiments only): a dict that memoises the fitted parts per (training matrix
fingerprint, M, noise level, verifier); a test checks that a cached run equals an uncached one.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit

from router.baselines.common import OUR_DEFINITION, Context, success, true_cells
from router.core import ability, difficulty
from router.core.exploration import CALL_CAP, draw_probes
from router.core.guards import check_non_transductive
from router.core.noise import LEVELS, N6, fit_verifier_rates, informative
from router.core.policy import OUT_OF_BUDGET, RouterV1, _V2Router
from router.data.schema import OutcomeMatrix
from router.settings import STOP_POSTERIOR_SD
from router.sim.verifier import FAIL, PASS

PREDICTIVES = ("plugin", "pavg")
EVIDENCE = ("n_updates_exact", "n_updates_noisy", "n_uninformative", "n_rate_undefined")


def fingerprint(m: OutcomeMatrix) -> str:
    """A hash of a matrix's tasks, models, scores, costs and availability (for the cache)."""
    h = hashlib.sha1()
    h.update("\x1f".join(map(str, m.tasks)).encode())
    h.update("\x1f".join(m.models).encode())
    for frame in (m.score, m.cost, m.available):
        h.update(np.ascontiguousarray(frame.to_numpy(dtype=float)).tobytes())
    return h.hexdigest()


def scored_ids(ctx: Context) -> list:
    """The task ids of the scored fold's problems (`ctx.exclude_problems`)."""
    p = ctx.problem_of
    return list(p.index[p.isin(ctx.exclude_problems).to_numpy()])


@dataclass
class V3Parts:
    v: object                      # V1Parts without M
    params: ability.AbilityParams
    dm: difficulty.DifficultyModel
    rates: object                  # VerifierRates or None (exact verdicts)


def fit_v3_parts(known: OutcomeMatrix, ctx: Context, noise: str, embed=None) -> V3Parts:
    """Everything v3 fits on the known models' training folds (S5 spec §12.1)."""
    scored = scored_ids(ctx)
    check_non_transductive(list(known.tasks), scored, ctx.problem_of)
    v = RouterV1().fit_parts(known, ctx)
    items = list(known.tasks)
    Y = success(known).T.to_numpy(dtype=float)
    params = ability.fit(Y, items, list(known.models), list(true_cells(known)),
                         scored_ids=scored, problem_of=ctx.problem_of)
    dm = difficulty.fit(items, pd.Series(params.b, index=items), ctx.content,
                        scored_ids=scored, problem_of=ctx.problem_of, embed=embed or ctx.embed)
    rates = None if noise == "exact" else fit_verifier_rates(known, ctx.verifier, noise)
    return V3Parts(v, params, dm, rates)


def observe(post: ability.NewModelPosterior, group, b: float, verdict: str, rates,
            counts: dict) -> bool:
    """One verdict on M into the Laplace posterior; `rates` None = exact. Counts the evidence."""
    if verdict not in (PASS, FAIL):
        return False
    if rates is None:
        post.update(group, b, verdict)
        counts["n_updates_exact"] += 1
        return True
    fr = rates.rates(group)
    if fr is None:
        counts["n_rate_undefined" if rates.level == N6 else "n_uninformative"] += 1
        return False
    f, r = fr
    if (f or r) and not informative(f, r):
        counts["n_uninformative"] += 1
        return False
    post.update(group, b, verdict, f, r)
    counts["n_updates_noisy" if (f or r) else "n_updates_exact"] += 1
    return True


@dataclass
class RouterV3:
    new_model: str
    labels: str = "gt_probes"
    cap: int = CALL_CAP
    noise: str = N6
    predictive: str = "plugin"
    learned: bool = True
    more_information: tuple = ()
    probe_set: dict | None = None
    frozen: bool = False
    cache: dict | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.labels not in ("gt_probes", "verifier"):
            raise ValueError(self.labels)
        if self.noise != "exact" and self.noise not in LEVELS:
            raise ValueError(self.noise)
        if self.predictive not in PREDICTIVES:
            raise ValueError(self.predictive)

    @property
    def name(self) -> str:
        base = "router_v3" + ("_pavg" if self.predictive == "pavg" else "")
        if self.noise == "exact":
            base += "_exactverdicts"
        elif self.noise != N6:
            base += f"_noise_{self.noise}"
        return (f"{base}_{self.labels}" + ("" if self.cap == CALL_CAP else f"_cap{self.cap}")
                + ("" if self.probe_set is None else "_fixedk"))

    @property
    def definition(self) -> str:
        return (f"{OUR_DEFINITION}: S5 spec §2, §12.1; new model {self.new_model}, pairing "
                f"{self.labels}, call cap {self.cap}, rates {self.noise}, {self.predictive}")

    def parts(self, known: OutcomeMatrix, ctx: Context) -> V3Parts:
        if self.cache is None:
            return fit_v3_parts(known, ctx, self.noise)
        key = (fingerprint(known), self.new_model, self.noise, id(ctx.verifier),
               ctx.exclude_problems, ctx.seed)
        if key not in self.cache:
            self.cache[key] = fit_v3_parts(known, ctx, self.noise)
        return self.cache[key]

    def fit(self, train: OutcomeMatrix, ctx: Context):
        M = self.new_model
        if M not in train.models:
            raise ValueError(M)
        check_non_transductive(list(train.tasks), scored_ids(ctx), ctx.problem_of)   # S4.6
        known = train.without(M)
        p = self.parts(known, ctx)
        groups = true_cells(train)
        if self.probe_set is not None:
            probes = {g: list(ts) for g, ts in sorted(self.probe_set.items()) if len(ts)}
        else:
            probes = draw_probes(groups, train.available[M], ctx.seed, cap=self.cap) if self.cap else {}
        ok = success(train)[M]
        b_of = pd.Series(p.params.b, index=p.params.items)
        post = ability.NewModelPosterior(p.params)
        counts = {g: dict.fromkeys(EVIDENCE, 0) for g in p.v.names}
        probe_cost, k_probe = {}, {}
        probe_usd, n_probes = 0.0, 0
        for g, ts in probes.items():
            costs = []
            for t in ts:
                if self.labels == "gt_probes":
                    verdict, ran = (PASS if bool(ok.at[t]) else FAIL), False
                    observe(post, g, float(b_of[t]), verdict, None, counts[g])   # exact
                else:
                    c = ctx.verifier.check(t, M)
                    verdict, ran = c.verdict, c.ran
                    observe(post, g, float(b_of[t]), verdict, p.rates, counts[g])
                cst = float(train.cost.at[t, M])
                costs.append(cst)
                probe_usd += cst + ctx.verifier_usd * ran
                n_probes += 1
            probe_cost[g] = float(np.mean(costs))
            k_probe[g] = len(ts)
        all_costs = [train.cost.at[t, M] for ts in probes.values() for t in ts]
        router = _V3Router(p, M, post, counts, probe_cost,
                           float(np.mean(all_costs)) if all_costs else None, k_probe, n_probes,
                           self.cap, self.predictive, self.frozen)
        router.probe_usd, router.n_probes = probe_usd, n_probes
        return router


class _V3Router(_V2Router):
    """v2's onboarding machinery with the ability model's posterior (S5 spec §12.1)."""

    def __init__(self, p: V3Parts, M, post, counts, probe_cost, mean_probe_cost, k_probe,
                 n_probes, cap, predictive, frozen):
        self.npost, self.params, self.dm, self.counts = post, p.params, p.dm, counts
        self.predictive = predictive
        gi = {g: i for i, g in enumerate(p.params.groups)}
        self._bq = {g: p.params.b[p.params.item_group == gi[g]] for g in p.v.names}
        self._mu = {g: p.params.mu_of(g) for g in p.v.names}
        v0 = p.params.sd_delta ** 2 + p.params.sd_gamma ** 2
        self._prior_val = {g: self._acc(g, p.params.delta_pool, v0) for g in p.v.names}
        self.prior_offset_sd = math.sqrt(v0)
        super().__init__(p.v, M, None, probe_cost, mean_probe_cost, k_probe, n_probes, cap,
                         p.rates, frozen=frozen)
        self.chosen["ability"] = {"sd_gamma": round(p.params.sd_gamma, 6),
                                  "sd_b": round(p.params.sd_b, 6),
                                  "sd_delta": round(p.params.sd_delta, 6),
                                  "em_rounds": int(p.params.em_rounds),
                                  "difficulty_alpha": float(p.dm.alpha),
                                  "difficulty_n_train": int(p.dm.n_train),
                                  "prior_offset_sd": round(self.prior_offset_sd, 6)}

    def _acc(self, g, m: float, var: float) -> float:
        eta = self._mu[g] + m - self._bq[g]
        if self.predictive == "pavg":
            eta = eta / math.sqrt(1.0 + math.pi * var / 8.0)
        return float(np.mean(expit(eta)))

    # posterior hooks
    def _mean(self, g) -> float:
        m, sd = self.npost.offset(g)
        return self._acc(g, m, sd ** 2)

    def _prior(self, g) -> float:
        return self._prior_val[g]

    def _stops(self, g) -> bool:
        return self.npost.offset(g)[1] <= STOP_POSTERIOR_SD

    def _bhat(self, g) -> float:
        text = getattr(self._task, "content_text", None)
        if isinstance(text, str) and text:
            b = float(self.dm.predict([text])[0])
            if not math.isnan(b):
                return b
        return float(np.mean(self._bq[g])) if len(self._bq[g]) else 0.0

    def _observe(self, g, verdict) -> bool:
        if verdict not in (PASS, FAIL):
            return False
        return observe(self.npost, g, self._bhat(g), verdict, self.rates, self.counts[g])

    def _after_update(self, g):
        for h in self.v.names:       # delta is shared: every group's SD and value move
            self._check(h)
        for h in self.v.names:
            self._refresh(h)

    def _report_groups(self):
        out = {}
        for g in self.v.names:
            m, sd = self.npost.offset(g)
            out[g] = {"state": self.state[g], "k_probe": self.k[g]["probe"],
                      "k_explore": self.k[g]["explore"],
                      "k_plan_verified": self.k[g]["plan_verified"],
                      "k_plan_unverified": self.k[g]["plan_unverified"], "k": self._k(g),
                      "k_at_end": self.k_at_end.get(g),
                      "offset_mean": round(m, 6), "offset_sd": round(sd, 6),
                      "a_hat_m": round(self._mean(g), 6),
                      "prior_mean": round(self._prior_val[g], 6),
                      "prior_offset_sd": round(self.prior_offset_sd, 6),
                      **self.counts[g], "m_entered": self.entered[g],
                      "plan": self.plan[g].name, "requests": self.requests[g]}
        return out


__all__ = ["RouterV3", "V3Parts", "fit_v3_parts", "observe", "fingerprint", "scored_ids",
           "EVIDENCE", "PREDICTIVES", "OUT_OF_BUDGET"]
