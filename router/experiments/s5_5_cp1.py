"""S5.5 checkpoint 1 read-outs (docs/research/S5_5_spec.md §6.4). Read-only.

No router version is built and nothing is scored on evaluation tasks. Four read-outs:

1. S5.6 Thompson condition (spec §6.1, open point T1): every cheap-first test of the ladder walk
   (`policy.cheap_first_ladder`), refitted on the development training folds exactly as
   `RouterV4.fit` builds its ladders, with whether the break-even ratio c_j / c_first lies inside
   the 90% interval of q_j's Jeffreys posterior on the group's own counts (T1 (a)), of the shrunk
   posterior (T1 (b)), and whether the threshold excludes a rung with q_j > 0 (T1 (c)). On the gate
   seed the ladders are checked against `RouterV4.fit`'s own.
2. `content_text` coverage per development population and family (spec §6.2).
3. Keep-rule read-outs (spec §1) from committed S5 outputs: v2 against A0 and against k-matched
   DimensionBest (`out/s5_e1_*.csv`); v4 against v1 in the same mode and against the fixed cascade
   (`out/s5_v4_seeds.csv`); the matched savings of E2 (`out/s5_e2_main_matched.csv`).
4. Every traced v1 and v4 point of E2's main run in S0.3's terms (`out/s5_e2_main_points.csv`).

Development figures, not results. No random draw is made.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_5_cp1
Writes router/experiments/out/s5_5_cp1_{thompson,thompson_summary,coverage,keep_v2,keep_v4,
keep_matched,grid}.csv.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from router.baselines.common import ACCEPT, ESCALATE, Context, true_cells, verdicts
from router.core import lookup as L
from router.core.policy import RouterV1, cheap_first_pays
from router.core.v4 import RouterV4
from router.experiments.s4_v1 import POPULATIONS, inputs
from router.settings import REPO_ROOT
from router.sim import stats
from router.sim.verifier import PASS, UNKNOWN

OUT = REPO_ROOT / "router" / "experiments" / "out"
TOL = 1e-9
INTERVAL = 0.90
E1_POPULATIONS = {"headline": "headline", "sensitivity": "sensitivity",
                  "all_eligible": "all_eligible"}
E1_N_SCORED = {"headline": 180, "sensitivity": 244, "all_eligible": 355}


# ------------------------------------------------------------------------------ 1. Thompson
def jeffreys_interval(s: float, n: float, level: float = INTERVAL) -> tuple[float, float]:
    """Central interval of Beta(s + 1/2, n - s + 1/2)."""
    a, b = s + 0.5, n - s + 0.5
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(beta_dist.ppf(lo, a, b)), float(beta_dist.ppf(hi, a, b))


def shrunk_interval(s: float, n: float, kappa: float, p: float,
                    level: float = INTERVAL) -> tuple[float, float] | None:
    """Central interval of Beta(s + kappa p, n - s + kappa (1 - p)); None when kappa is infinite
    or a parameter is not positive."""
    if math.isinf(kappa):
        return None
    a, b = s + kappa * p, n - s + kappa * (1 - p)
    if a <= 0 or b <= 0:
        return None
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(beta_dist.ppf(lo, a, b)), float(beta_dist.ppf(hi, a, b))


def walk_tests(target: tuple, candidates, flip: int | None = None) -> tuple[tuple, list[dict]]:
    """`policy.cheap_first_ladder` with every test recorded. `candidates` are (model, cost, q).
    `flip` reverses the outcome of the test with that index (for the "distinct ladders" count)."""
    ladder, c_first = [target[0]], float(target[1])
    tests = []
    for m, c, q in sorted(candidates, key=lambda x: (-x[1], x[0])):
        if not c < c_first:
            continue
        ratio = c / c_first
        passes = cheap_first_pays(q, c, c_first)
        idx = len(tests)
        tests.append({"model": m, "cost": c, "q": q, "c_first": c_first, "ratio": ratio,
                      "passes": bool(passes)})
        if passes != (flip == idx):
            ladder.insert(0, m)
            c_first = float(c)
    return tuple(ladder), tests


def ladder_inputs(train, ctx: Context, mode: str):
    """The ladder inputs of `RouterV4.fit` (router/core/v4.py), unchanged: per training group, the
    target, the candidates (model, mean verified cost, shrunk stop frequency) and the raw counts."""
    v = RouterV1(mode=mode).fit_parts(train, ctx)
    accept = mode == ACCEPT
    groups = true_cells(train)
    verdict, ran = verdicts(train, ctx.verifier)
    cost = train.cost + ctx.verifier_usd * ran.astype(float)
    stopv = (verdict == PASS) | ((verdict == UNKNOWN) if accept else False)
    S, n = L.group_counts(groups.to_numpy(), stopv.to_numpy(float), v.names)
    kq = L.kappa_from_rho(L.anova_rho(S, n))
    q_hat, p_pool = L.shrink(S, n, kq)
    Cg, _ = L.group_counts(groups.to_numpy(), cost.to_numpy(float), v.names)
    c_g = Cg / np.maximum(n, 1)[:, None]
    # a group whose training tasks never produce a verifier run under any model has no signal
    signal = (ran.groupby(groups).any().any(axis=1)).reindex(v.names).fillna(False)
    out = []
    for i, g in enumerate(v.names):
        k = L.best_direct(v.a_hat[i], v.cost[i], v.n_direct)
        target = train.models[k]
        cands, raw = [], {}
        for j, mod in enumerate(train.models):
            if mod == target:
                continue
            cands.append((mod, float(c_g[i, j]), float(q_hat[i, j])))
            raw[mod] = (float(S[i, j]), float(n[i]), float(p_pool[j]))
        out.append((g, target, float(c_g[i, k]), cands, raw, bool(signal[g])))
    return out, kq


def thompson_rows(check_gate: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    d = inputs()
    rows, checks = [], []
    for pop in POPULATIONS:
        m = d["mats"][pop]
        for seed in stats.SEEDS:
            ctx = Context(d["verifier"], content=d["content"], problem_of=d["problems"], seed=seed)
            folds = stats.dev_folds(m.tasks, seed)
            tasks = pd.Index(folds.index)
            for f in sorted(folds.unique()):
                te, tr = tasks[folds.to_numpy() == f], tasks[folds.to_numpy() != f]
                train = m.subset(list(tr))
                fctx = replace(ctx.for_fold(set(ctx.problem_of.reindex(te))), seed=seed)
                for mode in (ESCALATE, ACCEPT):
                    groups, kq = ladder_inputs(train, fctx, mode)
                    built = {}
                    for g, target, c_t, cands, raw, signal in groups:
                        ladder, tests = walk_tests((target, c_t), cands)
                        built[g] = list(ladder)
                        for x, t in enumerate(tests):
                            s, n, p = raw[t["model"]]
                            jl, jh = jeffreys_interval(s, n)
                            sh = shrunk_interval(s, n, kq, p)
                            binds_a = jl - TOL <= t["ratio"] <= jh + TOL
                            binds_b = sh is not None and sh[0] - TOL <= t["ratio"] <= sh[1] + TOL
                            alt = walk_tests((target, c_t), cands, flip=x)[0]
                            rows.append({
                                "population": pop, "seed": seed, "gate_seed": seed == stats.GATE_SEED,
                                "fold": int(f), "mode": mode, "group": g, "group_has_signal": signal,
                                "target": target, "model": t["model"], "test_index": x,
                                "q_shrunk": round(t["q"], 9), "S": int(s), "n": int(n),
                                "kappa_q": None if math.isinf(kq) else round(float(kq), 9),
                                "cost": round(t["cost"], 12), "c_first": round(t["c_first"], 12),
                                "ratio": round(t["ratio"], 9), "passes": t["passes"],
                                "jeffreys_lo": round(jl, 9), "jeffreys_hi": round(jh, 9),
                                "shrunk_lo": None if sh is None else round(sh[0], 9),
                                "shrunk_hi": None if sh is None else round(sh[1], 9),
                                "binds_a": bool(binds_a), "binds_b": bool(binds_b),
                                "threshold_excludes_q_pos": bool((not t["passes"]) and t["q"] > 0),
                                "ladder": ">".join(ladder), "ladder_if_flipped": ">".join(alt),
                                "flip_changes_ladder": alt != ladder})
                    if check_gate and seed == stats.GATE_SEED:
                        r = RouterV4(mode).fit(train, fctx)
                        checks.append({"population": pop, "fold": int(f), "mode": mode,
                                       "equal": r.chosen["ladders"] == built})
    df = pd.DataFrame(rows)
    return df, checks


def thompson_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (population, mode): all groups and signal groups only (spec §6.5), all seeds and the
    gate seed."""
    out = []
    parts = []
    for (pop, mode), g0 in df.groupby(["population", "mode"], sort=True):
        for groups, g in (("all_groups", g0), ("signal_groups", g0[g0.group_has_signal])):
            parts += [(pop, mode, groups, "all_seeds", g), (pop, mode, groups, "gate_seed", g[g.gate_seed])]
    for pop, mode, groups, scope, h in parts:
        fits = h.groupby(["seed", "fold"])
        out.append({
            "population": pop, "mode": mode, "groups": groups, "scope": scope,
            "n_fits": int(fits.ngroups), "n_tests": len(h),
            "n_tests_signal_groups": int(h.group_has_signal.sum()),
            "n_pass": int(h.passes.sum()), "n_fail": int((~h.passes).sum()),
            "n_binds_a": int(h.binds_a.sum()), "n_binds_b": int(h.binds_b.sum()),
            "n_threshold_excludes_q_pos": int(h.threshold_excludes_q_pos.sum()),
            "n_fits_with_binding_a": int(fits.binds_a.any().sum()),
            "n_binding_a_flip_changes_ladder": int((h.binds_a & h.flip_changes_ladder).sum()),
            "n_distinct_alt_ladders_binding_a": int(
                h[h.binds_a & h.flip_changes_ladder][["group", "ladder_if_flipped"]]
                .drop_duplicates().shape[0])})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ 2. coverage
def coverage() -> pd.DataFrame:
    d = inputs()
    rows = []
    for pop in POPULATIONS:
        m = d["mats"][pop]
        has = d["content"].reindex(m.tasks).notna()
        fam = m.family.astype(str)
        for f in sorted(fam.unique()):
            sel = (fam == f).to_numpy()
            rows.append({"population": pop, "family": f, "n_tasks": int(sel.sum()),
                         "n_with_text": int(has.to_numpy()[sel].sum())})
        rows.append({"population": pop, "family": "ALL", "n_tasks": len(m),
                     "n_with_text": int(has.sum())})
    out = pd.DataFrame(rows)
    out["share"] = (out.n_with_text / out.n_tasks).round(6)
    return out


# ------------------------------------------------------------------------------ 3. keep rules
def _beats(gap, sav):
    """A7's shape: gap >= 0 and saving >= 0, at least one strictly."""
    return (gap >= -TOL) & (sav >= -TOL) & ((gap > TOL) | (sav > TOL))


def _c_shape(gap, sav):
    """S0.3(c)'s shape: saving > 0 and gap >= -2."""
    return (gap >= -2 - TOL) & (sav > TOL)


def keep_v2() -> pd.DataFrame:
    rows = []
    for pop in E1_POPULATIONS:
        e = pd.read_csv(OUT / f"s5_e1_{pop}.csv")
        for (seed, labels, arm, k), g in e.groupby(["seed", "labels", "arm", "k"], sort=True):
            rows.append({
                "population": pop, "seed": int(seed), "labels": labels, "arm": arm, "k": int(k),
                "n_models": len(g),
                "v2_beats_k0_a7": int(_beats(g.gap_v2_vs_k0, g.saving_v2_vs_k0).sum()),
                "v2_c_shape_vs_k0": int(_c_shape(g.gap_v2_vs_k0, g.saving_v2_vs_k0).sum()),
                "v2_c_shape_vs_kmatched": int(_c_shape(g.gap_v2_vs_cmp, g.saving_v2_vs_cmp).sum()),
                "gap_v2_vs_k0_min": round(float(g.gap_v2_vs_k0.min()), 6),
                "gap_v2_vs_k0_max": round(float(g.gap_v2_vs_k0.max()), 6),
                "saving_v2_vs_k0_min": round(float(g.saving_v2_vs_k0.min()), 6),
                "saving_v2_vs_k0_max": round(float(g.saving_v2_vs_k0.max()), 6),
                "n_models_acceptance_equal_k0": int((g.gap_v2_vs_k0.abs() <= TOL).sum())})
    return pd.DataFrame(rows)


def keep_v4() -> pd.DataFrame:
    s = pd.read_csv(OUT / "s5_v4_seeds.csv")
    s = s[s.policy.isin(["router_v4", "router_v4_accept"])]
    cols = ["population", "seed", "policy", "acceptance", "cost_musd_per_task",
            "gap_vs_v1_same_mode", "gap_vs_v1_same_mode_lo", "gap_vs_v1_same_mode_hi",
            "saving_vs_v1_same_mode", "saving_vs_v1_same_mode_lo", "saving_vs_v1_same_mode_hi",
            "n_tasks_decision_differs_from_v1",
            "gap_vs_fixed_cascade", "gap_vs_fixed_cascade_lo", "gap_vs_fixed_cascade_hi",
            "saving_vs_fixed_cascade", "saving_vs_fixed_cascade_lo", "saving_vs_fixed_cascade_hi"]
    out = s[cols].sort_values(["population", "policy", "seed"]).reset_index(drop=True)
    out["v4_beats_v1_a7"] = _beats(out.gap_vs_v1_same_mode, out.saving_vs_v1_same_mode)
    return out.round(6)


def keep_matched() -> pd.DataFrame:
    mt = pd.read_csv(OUT / "s5_e2_main_matched.csv")
    mt = mt[(mt.run == "main") & (mt.subset == "all")]
    mt = mt[mt.family.isin(["v1", "v1_accept", "v4", "v4_accept"])]
    cols = ["seed", "family", "comparator", "comparator_acceptance", "matched", "policy",
            "acceptance", "cost_musd_per_task", "gap", "gap_lo", "gap_hi", "saving", "saving_lo",
            "saving_hi"]
    out = mt[cols].sort_values(["comparator", "family", "seed"]).reset_index(drop=True)
    # A9-style comparison: the v4 family's matched saving against the v1 family's, same mode,
    # same comparator, same seed
    v1 = out[out.family.isin(["v1", "v1_accept"])].assign(
        mode=lambda x: x.family.str.replace("v1", "", regex=False))
    v4 = out[out.family.isin(["v4", "v4_accept"])].assign(
        mode=lambda x: x.family.str.replace("v4", "", regex=False))
    j = v4.merge(v1[["seed", "comparator", "mode", "saving"]], on=["seed", "comparator", "mode"],
                 suffixes=("", "_v1"))
    out = out.merge(j[["seed", "comparator", "family", "saving_v1"]],
                    on=["seed", "comparator", "family"], how="left")
    out["v4_saving_strictly_above_v1"] = np.where(
        out.saving_v1.notna(), out.saving > out.saving_v1 + TOL, None)
    return out.round(6)


# ------------------------------------------------------------------------------ 4. the grid
def grid() -> pd.DataFrame:
    p = pd.read_csv(OUT / "s5_e2_main_points.csv")
    p = p[p.run == "main"]
    refs = ["best_single", "cellbest_pred", "ruleA_escalate_pred"]
    r = p[p.policy.isin(refs)].set_index(["seed", "policy"])
    fam = p[p.family.isin(["v1", "v1_accept", "v4", "v4_accept", "v4_ladder",
                           "v4_ladder_accept"])].copy()
    for c in refs:
        a = fam.seed.map(r.xs(c, level="policy").acceptance)
        cc = fam.seed.map(r.xs(c, level="policy").cost_musd_per_task)
        fam[f"gap_vs_{c}"] = fam.acceptance - a
        fam[f"saving_vs_{c}"] = 100 * (cc - fam.cost_musd_per_task) / cc
    fam["a_point"] = fam.saving_vs_best_single >= 20 - TOL
    fam["b_point"] = fam.gap_vs_best_single >= -2 - TOL
    fam["c_point"] = _c_shape(fam.gap_vs_cellbest_pred, fam.saving_vs_cellbest_pred)
    cols = ["seed", "family", "policy", "mode", "m", "L", "acceptance", "cost_musd_per_task",
            "n_give_up", "n_tasks_decision_differs_from_v1"] + \
        [f"{q}_vs_{c}" for c in refs for q in ("gap", "saving")] + ["a_point", "b_point", "c_point"]
    return fam[cols].sort_values(["family", "seed", "m", "L"]).reset_index(drop=True).round(6)


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"s5_5_cp1_{name}.csv", index=False, float_format="%.6f")


def run() -> None:
    write(grid(), "grid")
    write(keep_v2(), "keep_v2")
    write(keep_v4(), "keep_v4")
    write(keep_matched(), "keep_matched")
    write(coverage(), "coverage")
    df, checks = thompson_rows()
    write(df, "thompson")
    write(thompson_summary(df), "thompson_summary")
    bad = [c for c in checks if not c["equal"]]
    print(f"ladder check against RouterV4.fit (gate seed): {len(checks) - len(bad)} of "
          f"{len(checks)} fits equal")
    if bad:
        raise SystemExit(f"ladders differ from RouterV4.fit: {bad}")


if __name__ == "__main__":
    run()
