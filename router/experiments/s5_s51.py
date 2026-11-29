"""S5.1: evaluation of the ability model, held-out log-likelihood of a new model's outcomes
(docs/research/S5_spec.md §4, §12.4; rulings S1 (a), S2 (a); CLAIMS A6, R8, R11, R12; S4.6).

Per population (headline, sensitivity, all-eligible development splits, complete case), seed 0-4
(`stats.dev_folds`), fold, and held-out model M (each in turn, never pooled):
- fit on the known models x the training tasks: the hierarchical model and its difficulty predictor
  (as router v3, `core.v3.fit_v3_parts`, N6 rates), the 1PL and its own difficulty predictor (on the
  1PL's b), v1's shrunk table (the lookup model's prior) and the group predictor;
- M's probes: the first k of one permutation of the training tasks where M is available (stream 31,
  generator per (seed, fold, model index) as spec §12.3), k in {0, 10, 25, 50, 100}, no per-group cap
  (A6); labelled by the ground truth, with a verifier-label variant (noisy under the N6 rates; UNKNOWN
  never a label);
- predict M's S0.1 outcome on every scored task of the fold, from its predicted group and b̂:
  hierarchical, 1PL (both posterior predictive, probit-approximated, with the plug-in beside), the
  lookup table (v2's per-group Beta mean) and the pool base rate (its prior mean, the floor). k = 0 is
  the pool prior (never theta = 0, R11).
Scores: mean log-likelihood per task (nats; p clipped to [1e-12, 1 - 1e-12], clipped count
reported) and Brier, per (population, seed, M, labels, k, model, predictive); on the gate seed,
paired cluster-bootstrap CIs over problems (1,000) of the hierarchical model's difference from each
other model. Rankings: per (seed, fold, k), the Spearman correlation between the eight models' delta
from their k ground-truth probes (each held out in turn) and their delta from a hierarchical fit on
all eight models. sigma_gamma: the fitted value per fold, and a simulation at the gate seed's fold-0
fit (stream 36; 20 data sets; the recovery of sigma_gamma and the coverage of the 90% Laplace
interval of the offset after 25 ground-truth probes).

Development figures, not results. DP2 is decided in routing units (E1), not here.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_s51
Writes router/experiments/out/s5_s51_scores.csv, s5_s51_ci.csv, s5_s51_rank.csv, s5_s51_fits.csv,
s5_s51_sim.csv and s5_s51.json.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from router.baselines.common import Context, success, true_cells
from router.core import ability, difficulty
from router.core.noise import N6, informative
from router.core.stopping import GroupPosterior
from router.core.policy import _update
from router.core.v3 import fit_v3_parts
from router.experiments.s4_v1 import POPULATIONS, inputs
from router.settings import DP2_K_GRID, N_BOOT, REPO_ROOT
from router.sim import stats
from router.sim.verifier import FAIL, PASS

OUT = REPO_ROOT / "router" / "experiments" / "out"
KS = (0,) + tuple(DP2_K_GRID)
CLIP = 1e-12
N_SIM, SIM_PROBES, COVER_Z = 20, 25, 1.6448536269514722
MODELS = ("hier", "1pl", "lookup", "base")


class _H:
    def __init__(self, text):
        self.content_text = text


def probe_obs(post: ability.NewModelPosterior, probes, groups, b_of, labels, ok, verifier, M, rates):
    """The probes as `NewModelPosterior` observations (S5 spec §1.6): ground truth exact; verifier
    verdicts noisy under the rates (UNKNOWN, uninformative and undefined rates dropped)."""
    obs = []
    for t in probes:
        g = groups[t]
        if labels == "gt_probes":
            y, f, r = float(bool(ok.at[t])), 0.0, 0.0
        else:
            v = verifier.check(t, M).verdict
            if v not in (PASS, FAIL):
                continue
            fr = None if rates is None else rates.rates(g)
            if fr is None:
                continue
            f, r = fr
            if (f or r) and not informative(f, r):
                continue
            y = 1.0 if v == PASS else 0.0
        obs.append((post._gidx(g), float(b_of[t]), y, float(f), float(r)))
    return obs


def predict_ability(params, obs, groups_te, b_te):
    """(plug-in, posterior predictive) P(pass) for the scored tasks."""
    post = ability.NewModelPosterior(params, obs=list(obs))
    plug, pp = np.zeros(len(b_te)), np.zeros(len(b_te))
    for i, (g, b) in enumerate(zip(groups_te, b_te)):
        m, sd = post.offset(g)
        mu = post._mu(post._gidx(g))
        eta = mu + m - b
        plug[i] = expit(eta)
        pp[i] = expit(eta / math.sqrt(1.0 + math.pi * sd ** 2 / 8.0))
    return plug, pp, post


def predict_lookup(v, probes, groups, labels, ok, verifier, M, rates, groups_te):
    """v2's per-group Beta posterior mean (and the prior mean: the base rate) per scored task."""
    nd = v.n_direct
    post = {g: GroupPosterior.from_known(v.a_hat[i, :nd]) for i, g in enumerate(v.names)}
    for t in probes:
        g = groups[t]
        if labels == "gt_probes":
            post[g].update(PASS if bool(ok.at[t]) else FAIL)
        else:
            _update(post[g], verifier.check(t, M).verdict, rates, g)
    pool = float(np.mean(v.p[:nd]))
    lk = np.array([post[g].mean if g in post else pool for g in groups_te])
    base = np.array([post[g].prior_mean if g in post else pool for g in groups_te])
    return lk, base


def scores(p, y):
    pc = np.clip(p, CLIP, 1 - CLIP)
    ll = y * np.log(pc) + (1 - y) * np.log(1 - pc)
    return ll, (p - y) ** 2, int(((p < CLIP) | (p > 1 - CLIP)).sum())


def simulate(m, ctx, problems, seed=stats.GATE_SEED):
    """sigma_gamma recovery and offset coverage at the gate seed's fold-0 fit (stream 36)."""
    folds = stats.dev_folds(m.tasks, seed)
    tr, te = folds.index[folds != 0], folds.index[folds == 0]
    train = m.subset(list(tr))
    scored = list(problems.index[problems.isin(set(problems.reindex(te))).to_numpy()])
    items, models = list(train.tasks), list(train.models)
    ig = list(true_cells(train))
    full = ability.fit(success(train).T.to_numpy(float), items, models, ig,
                       scored_ids=scored, problem_of=problems)
    gen = stats.rng(seed, "s5_s51_sim")
    G = len(full.groups)
    rows = []
    for rep in range(N_SIM):
        gam = gen.normal(0.0, full.sd_gamma, size=(len(models), G))
        eta = full.mu[full.item_group][None, :] + full.delta[:, None] + gam[:, full.item_group] - full.b[None, :]
        Y = (gen.random(eta.shape) < expit(eta)).astype(float)
        refit = ability.fit(Y, items, models, ig, scored_ids=scored, problem_of=problems)
        cover, n = 0, 0
        for j, M in enumerate(models):
            keep = [x for x in range(len(models)) if x != j]
            p7 = ability.fit(Y[keep], items, [models[x] for x in keep], ig,
                             scored_ids=scored, problem_of=problems)
            idx = gen.permutation(len(items))[:SIM_PROBES]
            obs =[(int(p7.item_group[i]), float(p7.b[i]), float(Y[j, i]), 0.0, 0.0) for i in idx]
            post = ability.NewModelPosterior(p7, obs=obs)
            for gi, g in enumerate(p7.groups):
                mean, sd = post.offset(g)
                true = full.mu[full.groups.index(g)] + full.delta[j] + gam[j, full.groups.index(g)] \
                    - p7.mu[gi]
                cover += abs(true - mean) <= COVER_Z * sd
                n += 1
        rows.append({"rep": rep, "sd_gamma_true": full.sd_gamma, "sd_gamma_refit": refit.sd_gamma,
                     "sd_gamma_ratio": refit.sd_gamma / full.sd_gamma,
                     "offset_90_coverage": cover / n, "n_offsets": n})
    return rows


def run():
    d = inputs()
    problems = d["problems"]
    score_rows, rank_rows, fit_rows, sim_rows, ci_rows = [], [], [], [], []
    for pop in POPULATIONS:
        m = d["mats"][pop]
        for seed in stats.SEEDS:
            gate = seed == stats.GATE_SEED
            ctx = Context(d["verifier"], content=d["content"], problem_of=problems, seed=seed)
            folds = stats.dev_folds(m.tasks, seed)
            acc = {}           # (M, labels, k, model, predictive) -> per-task frames
            for f in sorted(int(x) for x in folds.unique()):
                tr, te = folds.index[folds != f], folds.index[folds == f]
                train = m.subset(list(tr))
                fctx = ctx.for_fold(set(problems.reindex(te)))
                scored = list(problems.index[problems.isin(fctx.exclude_problems).to_numpy()])
                groups = true_cells(train)
                ok_all = success(m)
                delta_probe = {k: {} for k in KS if k > 0}
                full = ability.fit(success(train).T.to_numpy(float), list(train.tasks), list(train.models),
                                   list(groups), scored_ids=scored, problem_of=problems)
                for j, M in enumerate(m.models):
                    known = train.without(M)
                    p = fit_v3_parts(known, fctx, N6)
                    params, dm, v = p.params, p.dm, p.v
                    p1 = ability.fit(success(known).T.to_numpy(float), list(known.tasks),
                                     list(known.models), kind="1pl", scored_ids=scored, problem_of=problems)
                    dm1 = difficulty.fit(list(known.tasks), pd.Series(p1.b, index=list(known.tasks)),
                                         ctx.content, scored_ids=scored, problem_of=problems)
                    fit_rows.append({"population": pop, "seed": seed, "fold": f, "new_model": M,
                                     "sd_gamma": params.sd_gamma, "sd_b": params.sd_b,
                                     "sd_delta": params.sd_delta, "em_rounds": params.em_rounds,
                                     "difficulty_alpha": dm.alpha, "sd_theta_1pl": p1.sd_delta,
                                     "difficulty_alpha_1pl": dm1.alpha})
                    texts = ctx.content.reindex(te)
                    gte = [v.read(_H(x)) if isinstance(x, str) and x else None for x in texts]
                    gte = [g if g in v.names else None for g in gte]
                    bh = dm.predict(list(texts))
                    mean_b = {g: float(np.mean(params.b[params.item_group == params.groups.index(g)]))
                              for g in params.groups}
                    bh = np.array([b if not math.isnan(b) else mean_b.get(g, float(np.mean(params.b)))
                                   for b, g in zip(bh, gte)])
                    b1 = dm1.predict(list(texts))
                    b1 = np.where(np.isnan(b1), float(np.mean(p1.b)), b1)
                    y = ok_all.loc[te, M].to_numpy(float)
                    pool = np.array(sorted(train.tasks[train.available[M].astype(bool).to_numpy()]))
                    perm = list(pool[stats.rng(1000 * seed + 10 * f + j, "s5_s51_probes").permutation(len(pool))])
                    b_of = pd.Series(params.b, index=params.items)
                    b1_of = pd.Series(p1.b, index=p1.items)
                    ok = success(train)[M]
                    for lab in ("gt_probes", "verifier"):
                        for k in KS:
                            if k > len(perm):
                                continue
                            probes = perm[:k]
                            base_post = ability.NewModelPosterior(params)
                            obs = probe_obs(base_post, probes, groups, b_of, lab, ok, ctx.verifier, M, p.rates)
                            plug, pp, post = predict_ability(params, obs, gte, bh)
                            post1 = ability.NewModelPosterior(p1)
                            obs1 = probe_obs(post1, probes, groups, b1_of, lab, ok, ctx.verifier, M, p.rates)
                            plug1, pp1, _ = predict_ability(p1, obs1, ["all"] * len(te), b1)
                            lk, base = predict_lookup(v, probes, groups, lab, ok, ctx.verifier, M, p.rates, gte)
                            if lab == "gt_probes" and k > 0:
                                delta_probe[k][M] = float(post.mean[0])
                            preds = {("hier", "predictive"): pp, ("hier", "plugin"): plug,
                                     ("1pl", "predictive"): pp1, ("1pl", "plugin"): plug1,
                                     ("lookup", "mean"): lk, ("base", "mean"): base}
                            for (mod, kind), pr in preds.items():
                                ll, br, nc = scores(pr, y)
                                key = (M, lab, k, mod, kind)
                                acc.setdefault(key, []).append(pd.DataFrame(
                                    {"ll": ll, "brier": br, "clipped": (pr < CLIP) | (pr > 1 - CLIP)},
                                    index=te))
                for k, dp in delta_probe.items():
                    if len(dp) == len(m.models):
                        a = [dp[x] for x in m.models]
                        b = [float(full.delta[full.models.index(x)]) for x in m.models]
                        rank_rows.append({"population": pop, "seed": seed, "fold": f, "k": k,
                                          "spearman": float(spearmanr(a, b)[0])})
            frames = {key: pd.concat(v) for key, v in acc.items()}
            for (M, lab, k, mod, kind), fr in frames.items():
                score_rows.append({"population": pop, "seed": seed, "gate_seed": gate, "new_model": M,
                                   "labels": lab, "k": k, "model": mod, "predictive": kind,
                                   "n_tasks": len(fr), "mean_ll": float(fr.ll.mean()),
                                   "brier": float(fr.brier.mean()), "n_clipped": int(fr.clipped.sum())})
            if gate:
                for (M, lab, k, mod, kind), fr in frames.items():
                    if mod != "hier":
                        continue
                    others = [("1pl", kind), ("lookup", "mean"), ("base", "mean")]
                    for om, ok_ in others:
                        o = frames[(M, lab, k, om, ok_)]
                        pf = pd.DataFrame({"ll_a": fr.ll, "ll_b": o.ll.loc[fr.index],
                                           "br_a": fr.brier, "br_b": o.brier.loc[fr.index]})
                        cl = problems.reindex(pf.index)
                        dll = stats.bootstrap(pf, stats.mean_diff("ll_a", "ll_b", 1.0), clusters=cl, n_boot=N_BOOT)
                        dbr = stats.bootstrap(pf, stats.mean_diff("br_a", "br_b", 1.0), clusters=cl, n_boot=N_BOOT)
                        ci_rows.append({"population": pop, "new_model": M, "labels": lab, "k": k,
                                        "hier_predictive": kind, "other": om, "other_predictive": ok_,
                                        "ll_diff": dll.point, "ll_diff_lo": dll.lo, "ll_diff_hi": dll.hi,
                                        "brier_diff": dbr.point, "brier_diff_lo": dbr.lo,
                                        "brier_diff_hi": dbr.hi})
        sim_rows += [{"population": pop, **r} for r in simulate(m, ctx, problems)]
    res = {"spec": "docs/research/S5_spec.md §4, §12.4", "k": list(KS), "seeds": list(stats.SEEDS),
           "gate_seed": stats.GATE_SEED, "n_boot": N_BOOT, "clip": CLIP, "n_sim": N_SIM,
           "sim_probes": SIM_PROBES, "populations": {p: d["counts"][p] for p in POPULATIONS}}
    return res, pd.DataFrame(score_rows), pd.DataFrame(ci_rows), pd.DataFrame(rank_rows), \
        pd.DataFrame(fit_rows), pd.DataFrame(sim_rows)


def main():
    res, sc, ci, rk, fits, sim = run()
    OUT.mkdir(parents=True, exist_ok=True)
    sc.round(10).to_csv(OUT / "s5_s51_scores.csv", index=False, lineterminator="\n")
    ci.round(10).to_csv(OUT / "s5_s51_ci.csv", index=False, lineterminator="\n")
    rk.round(10).to_csv(OUT / "s5_s51_rank.csv", index=False, lineterminator="\n")
    fits.round(10).to_csv(OUT / "s5_s51_fits.csv", index=False, lineterminator="\n")
    sim.round(10).to_csv(OUT / "s5_s51_sim.csv", index=False, lineterminator="\n")
    (OUT / "s5_s51.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")


if __name__ == "__main__":
    main()
