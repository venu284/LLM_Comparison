"""S5.5 candidates on the development split, and K5 (d) (docs/research/S5_5_spec.md §9.2-§9.4, §9.6).

Each candidate family over `MS_EXT` beside router v1's family in the same modes, the S4 references
and K5 (d), on the headline development split (195 tasks), `stats.dev_folds`, seeds 0-4. Seed 0 is
the gate seed. Development figures, not results.

Candidates:
- `uacc`: `router_v4_uacc` over `MS_EXT` (escalate base, joint L = 2.0), plus the forced variant
  `router_v4_uacc_ladder` at m = 0.02;
- `pool`: `router_v4_pool` and `router_v4_pool_accept` over `MS_EXT` (L = 2.0), with the
  all-eligible development population as the pool;
- `knn`: `router_v1_knn` and `router_v1_knn_accept` over `MS_EXT` (K = 10, MiniLM embeddings,
  sha256-checked).

Outputs (`out/s5_5_<candidate>_*.csv`):
- `points`: per (seed, version) acceptance, cost, give-ups, the tasks decided differently from v1
  in the same mode and at the same m, and paired gaps and savings against the S4 references and v1
  in the same mode (cluster-bootstrap CIs on the gate seed);
- `k5_table`: SR2's eligibility per point and seed (`selection.evaluate` with key 100), v1's points
  included;
- `k5`: K5 (d) per seed and family: both families' cheapest eligible points, and whether the
  candidate's is strictly cheaper. The gate seed decides;
- `seed0`: every S2 metric at the gate seed (`s2_baselines.row`);
- `fits`: per fold, each candidate's fit record at m = 0.02;
- `shuffled`: the one-sided shuffled-label check at m = 0.02, gate seed (`N_SHUFFLES` shuffles).

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_5_cands {uacc|pool|knn}
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from router.baselines import embeddings
from router.baselines.cascade import FixedCascade
from router.baselines.common import ACCEPT, ESCALATE, success
from router.baselines.lookup import CellBest, CellRule
from router.baselines.run import run_dev, shuffled_check_fails, shuffled_mean_interval
from router.baselines.static import BestSingle
from router.core.knn_residual import RouterV1KNN
from router.core.policy import DEFAULT_MARGIN, RouterV1
from router.core.v4_variants import RouterV4Pool, RouterV4Uacc
from router.experiments.s2_baselines import N_SHUFFLES, compare, row
from router.experiments.s4_v1 import REFS, inputs
from router.experiments.s5_5_grid import MS_EXT
from router.experiments.s5_e2 import context
from router.settings import REPO_ROOT
from router.sim import metrics, selection, stats

OUT = REPO_ROOT / "router" / "experiments" / "out"
POP = "headline"
DECISION = ["action", "final_model", "n_calls"]
V1_FAMILY = {ESCALATE: "v1", ACCEPT: "v1_accept"}


def families(cand: str, d) -> list[tuple[str, str, list]]:
    """(family, mode, [(m, policy)]) for the candidate's families."""
    pool = d["mats"]["all_eligible"]
    if cand == "uacc":
        return [("v4_uacc", ESCALATE, [(m, RouterV4Uacc(margin=m)) for m in MS_EXT])]
    if cand == "pool":
        return [(f, mode, [(m, RouterV4Pool(mode, margin=m, pool=pool)) for m in MS_EXT])
                for f, mode in (("v4_pool", ESCALATE), ("v4_pool_accept", ACCEPT))]
    if cand == "knn":
        return [(f, mode, [(m, RouterV1KNN(mode, margin=m)) for m in MS_EXT])
                for f, mode in (("v1_knn", ESCALATE), ("v1_knn_accept", ACCEPT))]
    raise ValueError(cand)


def extras(cand: str) -> list:
    return [RouterV4Uacc(force_ladder=True)] if cand == "uacc" else []


def baselines() -> list:
    return [BestSingle(), CellBest("pred"), CellRule("A", ESCALATE, "pred"), FixedCascade(ESCALATE)]


def plan(cand: str, d):
    fams = families(cand, d)
    v1 = [(V1_FAMILY[mode], mode, [(m, RouterV1(mode=mode, margin=m)) for m in MS_EXT])
          for mode in dict.fromkeys(mode for _, mode, _ in fams)]
    entries = []                    # (family, mode, m, policy, v1 twin name)
    for fam, mode, pts in v1 + fams:
        for m, p in pts:
            entries.append((fam, mode, m, p, RouterV1(mode=mode, margin=m).name))
    for p in extras(cand):
        entries.append((p.name, p.mode, p.margin, p, RouterV1(mode=p.mode, margin=p.margin).name))
    base = baselines()
    names = [e[3].name for e in entries] + [b.name for b in base]
    assert len(names) == len(set(names)), "policy names collide"
    assert {b.name for b in base} == set(REFS.values())
    return fams, v1, entries, base


def point_rows(seed, outs, entries, problems, ci) -> list:
    rows = []
    for fam, mode, m, p, twin in entries:
        o = outs[p.name]
        b = outs[twin].loc[o.index]
        r = {"seed": seed, "gate_seed": seed == stats.GATE_SEED, "policy": p.name, "family": fam,
             "mode": mode, "m": m, "acceptance": metrics.acceptance(o),
             "cost_musd_per_task": 1e3 * float(o.cost_usd.mean()),
             "n_give_up": int((o.action == "give_up").sum()), "v1_same_mode_m": twin,
             "n_tasks_decision_differs_from_v1": int((o[DECISION] != b[DECISION]).any(axis=1).sum())}
        refs = {**REFS, "v1_same_mode": twin}
        for tag, ref in refs.items():
            if ref == p.name:
                continue
            f = metrics.paired_frame(o, outs[ref], ("x", "r"))
            one = np.ones(len(f))
            r[f"gap_vs_{tag}"] = stats.mean_diff("accepted_x", "accepted_r")(f, one)
            r[f"saving_vs_{tag}"] = stats.saving_pct("cost_x", "cost_r")(f, one)
            if ci:
                c = compare(o, outs[ref], problems)
                r[f"gap_vs_{tag}_lo"], r[f"gap_vs_{tag}_hi"] = c["gap_points"][1:]
                r[f"saving_vs_{tag}_lo"], r[f"saving_vs_{tag}_hi"] = c["saving_pct"][1:]
        rows.append(r)
    return rows


def k5_rows(seed, table, fams, v1) -> list:
    rows = []
    v1_of = {mode: [p.name for _, p in pts] for _, mode, pts in v1}
    for fam, mode, pts in fams:
        c = selection.cheapest_eligible(table, [p.name for _, p in pts])
        b = selection.cheapest_eligible(table, v1_of[mode])
        kept = c is not None and (b is None or selection.strictly_cheaper(c.cost_musd_per_task,
                                                                          b.cost_musd_per_task))
        rows.append({"seed": seed, "gate_seed": seed == stats.GATE_SEED, "family": fam, "mode": mode,
                     "v1_family": V1_FAMILY[mode],
                     "n_eligible": int(table[table.candidate.isin([p.name for _, p in pts])].eligible.sum()),
                     "cheapest_eligible": None if c is None else c.candidate,
                     "cheapest_eligible_acceptance": None if c is None else c.acceptance,
                     "cheapest_eligible_cost_musd": None if c is None else c.cost_musd_per_task,
                     "v1_n_eligible": int(table[table.candidate.isin(v1_of[mode])].eligible.sum()),
                     "v1_cheapest_eligible": None if b is None else b.candidate,
                     "v1_cheapest_eligible_acceptance": None if b is None else b.acceptance,
                     "v1_cheapest_eligible_cost_musd": None if b is None else b.cost_musd_per_task,
                     "kept_k5d": bool(kept)})
    return rows


FIT_KEYS = ("t", "t_acc", "t_acc_never", "loss_acc", "rescue_budget", "accept_rows", "accept_positives",
            "accept_rows_by_family", "accept_positives_by_family", "platt_accept", "n_accept_scored",
            "pool_train_tasks", "pool_rows", "pool_positives", "headline_rows", "headline_positives",
            "platt", "pool_problems_excluded", "lambda", "lambda_inf", "w", "brier",
            "n_decision_rows", "n_train_give_up", "ladder_chosen", "ladders", "kappa", "kappa_q")


def fit_rows(seed, outs, fams) -> list:
    rows = []
    for fam, mode, pts in fams:
        p = dict(pts)[DEFAULT_MARGIN]
        for f in outs[p.name].attrs["fits"]:
            ch = f["chosen"] or {}
            rec = {k: ch[k] for k in FIT_KEYS if k in ch}
            if "give_up" in ch:
                rec["n_scored_give_up"] = len(ch["give_up"])
            rows.append({"seed": seed, "policy": p.name, "fold": f["fold"],
                         "record": json.dumps(rec, sort_keys=True, default=str)})
    return rows


def shuffled(b, m, ctx, folds) -> dict:
    ok = success(m)
    rand_exp = 100 * float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    accs = [metrics.acceptance(run_dev(b, m, ctx, folds, seed=stats.GATE_SEED, shuffle_seed=k))
            for k in range(N_SHUFFLES)]
    mean, lo, hi = shuffled_mean_interval(accs)
    return {"policy": b.name, "n_shuffles": N_SHUFFLES, "shuffled_mean": mean, "shuffled_mean_lo": lo,
            "shuffled_mean_hi": hi, "random_expected": rand_exp,
            "one_sided_check": "fail" if shuffled_check_fails(lo, rand_exp) else "pass"}


def run(cand: str) -> dict:
    embeddings.verify()
    d = inputs()
    m = d["mats"][POP]
    problems = d["problems"]
    fams, v1, entries, base = plan(cand, d)
    order = [e[3].name for e in entries]
    pts, tables, k5, seed0, fits = [], [], [], [], []
    shuf = []
    for seed in stats.SEEDS:
        gate = seed == stats.GATE_SEED
        ctx = context(d, seed)
        folds = stats.dev_folds(m.tasks, seed)
        outs = {b.name: run_dev(b, m, ctx, folds, seed=seed) for b in base}
        for _, _, _, p, _ in entries:
            outs[p.name] = run_dev(p, m, ctx, folds, seed=seed)
        pts += point_rows(seed, outs, entries, problems, gate)
        table = selection.evaluate({n: outs[n] for n in order},
                                   {r: outs[r] for r in selection.REFERENCES},
                                   problems.reindex(m.tasks), seed, selection.K5_KEY, order)
        tables.append(table.assign(seed=seed, gate_seed=gate))
        k5 += k5_rows(seed, table, fams, v1)
        fits += fit_rows(seed, outs, fams)
        if gate:
            floor = metrics.acceptance(outs["best_single"])
            refs = {tag: outs[ref] for tag, ref in REFS.items()}
            for fam, mode, mm, p, twin in entries:
                if fam in V1_FAMILY.values():
                    continue
                g0 = row(p.name, outs[p.name], {**refs, "v1_same_mode": outs[twin]}, problems, floor, m)
                seed0.append({"family": fam, "m": mm, **g0, "floor": floor})
            for _, _, ps in fams:
                shuf.append(shuffled(dict(ps)[DEFAULT_MARGIN], m, ctx, folds))
    tab = pd.concat(tables)
    tab = tab[["seed", "gate_seed"] + [c for c in tab.columns if c not in ("seed", "gate_seed")]]
    return {"points": pd.DataFrame(pts), "k5_table": tab, "k5": pd.DataFrame(k5),
            "seed0": pd.DataFrame(seed0), "fits": pd.DataFrame(fits), "shuffled": pd.DataFrame(shuf)}


def main(cand: str) -> None:
    out = run(cand)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        df.round(10).to_csv(OUT / f"s5_5_{cand}_{k}.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(out["k5"].round(3).to_string(index=False))
    p = out["points"]
    print(p[p.gate_seed][["policy", "acceptance", "cost_musd_per_task", "n_give_up",
                          "n_tasks_decision_differs_from_v1", "gap_vs_best_single",
                          "gap_vs_cellbest_pred"]].round(3).to_string(index=False))
    print(out["shuffled"].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "uacc")
