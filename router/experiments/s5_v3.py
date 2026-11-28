"""S5 checkpoint 2: router v3 (v2 with the hierarchical ability model) on the S4 protocol
(docs/research/S5_spec.md §2, §12.1; rulings V1 (a), V2 (a), N6).

The protocol is `s4_v2.run` unchanged (S4 spec §4.2): three populations (P1 (b)), seeds 0-4,
`stats.dev_folds`, every model held out in turn, both pairings, probes from stream 21 under S0.13's
limits, every tenth request explored, cap 100, every task of the scored fold scored. Comparators
k = 0, k-matched DimensionBest at v3's k (A5's label mix) and k = inf, as S4. Added per row, on the
same folds and probes:
- router v2 with the N6 rates (`router_v2_noisy_n6`), and v3 against it, paired (gap, saving, the
  tasks whose decision differs; paired cluster-bootstrap CIs on the gate seed);
- the posterior-averaged variant `router_v3_pavg` (V1's logged variant): acceptance, cost, and its
  gap and saving against the plug-in v3 and against k = 0;
- the evidence of v3's posterior (updates exact and noisy, uninformative, rate undefined), summed;
- per fold the fitted ability-model scales (`s5_v3_fits.csv`): sd_gamma, sd_b, sd_delta, EM rounds,
  the difficulty predictor's alpha, and the offset's prior SD (a group stops before any evidence when
  it is <= 0.5).

Development figures, not results.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_v3
Writes router/experiments/out/s5_v3_seeds.csv, s5_v3_seed0.csv, s5_v3_groups.csv, s5_v3_fits.csv
and s5_v3.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from router.baselines.run import run_dev
from router.core.noise import N6
from router.core.policy import RouterV2
from router.core.v3 import EVIDENCE, RouterV3
from router.experiments import s4_v2
from router.experiments.s2_baselines import compare
from router.settings import REPO_ROOT
from router.sim import metrics, stats

OUT = REPO_ROOT / "router" / "experiments" / "out"
GROUP_KEYS = ("state", "k_probe", "k_explore", "k_plan_verified", "k_plan_unverified", "k",
              "k_at_end", "requests", "prior_mean", "prior_offset_sd", "offset_mean", "offset_sd",
              "a_hat_m", "m_entered", "plan") + EVIDENCE
DECISION = ["action", "final_model", "n_calls"]


def n_differ(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """Scored tasks on which two runs' decisions differ (action, final model, calls)."""
    b = b.loc[a.index]
    return int((a[DECISION] != b[DECISION]).any(axis=1).sum())


def paired(a: pd.DataFrame, b: pd.DataFrame, tag: str, problems, gate: bool) -> dict:
    f = metrics.paired_frame(a, b, ("x", "r"))
    one = np.ones(len(f))
    r = {f"gap_vs_{tag}": stats.mean_diff("accepted_x", "accepted_r")(f, one),
         f"saving_vs_{tag}": stats.saving_pct("cost_x", "cost_r")(f, one)}
    if gate:
        c = compare(a, b, problems)
        r[f"gap_vs_{tag}_lo"], r[f"gap_vs_{tag}_hi"] = c["gap_points"][1:]
        r[f"saving_vs_{tag}_lo"], r[f"saving_vs_{tag}_hi"] = c["saving_pct"][1:]
    return r


def evidence(o: pd.DataFrame, keys) -> dict:
    gs = [g for f in o.attrs["fits"] for g in f["chosen"]["groups"].values()]
    return {k: int(sum(g.get(k, 0) for g in gs)) for k in keys}


def make_extra(cache: dict, fit_rows: list):
    def extra(c: dict) -> dict:
        v3, m, ctx, folds, k0 = c["v2"], c["m"], c["ctx"], c["folds"], c["k0"]
        M, lab, gate, problems = c["M"], c["labels"], c["gate"], c["problems"]
        for f in v3.attrs["fits"]:
            fit_rows.append({"population": c["population"], "seed": c["seed"], "new_model": M,
                             "labels": lab, "fold": f["fold"], **f["chosen"]["ability"]})
        v2 = run_dev(RouterV2(M, lab, noise=N6), m, ctx, folds, seed=c["seed"])
        pv = run_dev(RouterV3(M, lab, predictive="pavg", cache=cache), m, ctx, folds, seed=c["seed"])
        r = {f"v3_{k}": v for k, v in evidence(v3, EVIDENCE).items()}
        r.update({"v2_acceptance": metrics.acceptance(v2),
                  "v2_cost_musd_per_task": 1e3 * float(v2.cost_usd.mean()),
                  "n_tasks_decision_differs_from_v2": n_differ(v3, v2)})
        r.update(paired(v3, v2, "v2", problems, gate))
        r.update({f"v2_{k}": v for k, v in evidence(v2, EVIDENCE).items()})
        r.update({"pavg_acceptance": metrics.acceptance(pv),
                  "pavg_cost_musd_per_task": 1e3 * float(pv.cost_usd.mean()),
                  "pavg_n_tasks_decision_differs_from_v3": n_differ(pv, v3)})
        for tag, ref in (("v3", v3), ("k0", k0)):
            r.update({f"pavg_{k}": v for k, v in paired(pv, ref, tag, problems, False).items()})
        return r
    return extra


def main():
    cache: dict = {}
    fit_rows: list = []
    res, rows, seed0, groups = s4_v2.run(make=lambda M, lab: RouterV3(M, lab, cache=cache),
                                         extra=make_extra(cache, fit_rows), group_keys=GROUP_KEYS)
    res["spec"] = "docs/research/S5_spec.md §2, §12.1"
    res["noise_level"] = N6
    OUT.mkdir(parents=True, exist_ok=True)
    rows.round(10).to_csv(OUT / "s5_v3_seeds.csv", index=False, lineterminator="\n")
    seed0.round(10).to_csv(OUT / "s5_v3_seed0.csv", index=False, lineterminator="\n")
    groups.round(10).to_csv(OUT / "s5_v3_groups.csv", index=False, lineterminator="\n")
    pd.DataFrame(fit_rows).round(10).to_csv(OUT / "s5_v3_fits.csv", index=False, lineterminator="\n")
    (OUT / "s5_v3.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    g = rows[rows.gate_seed]
    print(g[["population", "new_model", "labels", "acceptance", "v2_acceptance", "gap_vs_v2",
             "saving_vs_v2", "n_tasks_decision_differs_from_v2", "gap_vs_k0", "saving_vs_k0",
             "gap_vs_kmatched", "saving_vs_kmatched", "groups_stopped"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
