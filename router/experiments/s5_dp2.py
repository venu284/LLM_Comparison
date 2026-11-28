"""DP2 by the ruled rule (docs/research/S5_spec.md §6; CLAIMS §3 with A7), from E1's rows.

The deciding rows: population headline, pairing `gt_probes`, arm A1, the v3 posterior, the gate
seed, each held-out model and each k of `DP2_K_GRID`. Per (k, model):
- condition (i), v3 against k-matched DimensionBest on the same probes (D2, S0.3(c)'s shape):
  saving > 0 and gap >= -2 points;
- condition (ii), v3 against v2 on the same arm and probes (A7): gap >= 0 and saving >= 0, at least
  one strictly, and not the same decision on every scored task.
A model counts at k when it meets both (our reading, spec §6). DP2 holds at k when at least
`MIN_MODELS` of the 8 count at k; DP2 is "yes" when it holds at one or more reached k, "no" when it
holds at none, "not reached" when no k is reached (D8: k reached for every held-out model).
Comparisons use `TOL` = 1e-9 (spec §6). The separate reading (5 of 8 on each condition, possibly
different models) is reported beside, labelled as not the rule. "At the threshold" (S0.8) is a label
only: the gate-seed value clears its threshold but another seed falls to it or below, or its CI
lower bound is at or below it, or its margin is under `AT_THRESHOLD_MARGIN`.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_dp2
Reads router/experiments/out/s5_e1_headline.csv; writes s5_dp2.json and s5_dp2_models.csv.
"""

from __future__ import annotations

import json

import pandas as pd

from router.settings import AT_THRESHOLD_MARGIN, DP2_K_GRID, REPO_ROOT

OUT = REPO_ROOT / "router" / "experiments" / "out"
TOL = 1e-9
GAP_FLOOR = -2.0          # D2: S0.3(c)'s tolerance in points
MIN_MODELS = 5            # D6: a strict majority of the 8 held-out models
POP, LABELS, ARM = "headline", "gt_probes", "A1"


def cond_i(gap: float, saving: float) -> bool:
    return saving > TOL and gap >= GAP_FLOOR - TOL


def cond_ii(gap: float, saving: float, n_differ: int) -> bool:
    return (n_differ > 0 and gap >= -TOL and saving >= -TOL and (gap > TOL or saving > TOL))


def _at_threshold(value, lo, others, threshold) -> bool:
    return (any(o <= threshold + TOL for o in others) or (lo is not None and lo <= threshold + TOL)
            or value - threshold < AT_THRESHOLD_MARGIN)


def labels_for(row: pd.Series, others: pd.DataFrame) -> dict:
    """S0.8 labels for one gate-seed row that meets a condition (reporting only)."""
    out = {}
    if cond_i(row.gap_v3_vs_cmp, row.saving_v3_vs_cmp):
        out["i_saving_at_threshold"] = _at_threshold(row.saving_v3_vs_cmp, row.get("saving_v3_vs_cmp_lo"),
                                                     list(others.saving_v3_vs_cmp), 0.0)
        out["i_gap_at_threshold"] = _at_threshold(row.gap_v3_vs_cmp, row.get("gap_v3_vs_cmp_lo"),
                                                  list(others.gap_v3_vs_cmp), GAP_FLOOR)
    if cond_ii(row.gap_v3_vs_v2, row.saving_v3_vs_v2, row.n_tasks_decision_differs_v3_v2):
        for q in ("gap", "saving"):
            v = row[f"{q}_v3_vs_v2"]
            if v > TOL:
                out[f"ii_{q}_at_threshold"] = _at_threshold(v, row.get(f"{q}_v3_vs_v2_lo"),
                                                            list(others[f"{q}_v3_vs_v2"]), 0.0)
    return out


def evaluate(rows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    d = rows[(rows.population == POP) & (rows.labels == LABELS) & (rows.arm == ARM)]
    gate = d[d.gate_seed.astype(bool)]
    models = sorted(gate.new_model.unique())
    per_model, per_k = [], {}
    for k in DP2_K_GRID:
        gk = gate[gate.k == k]
        reached = len(gk) == len(models) and bool(gk.k_reached.astype(bool).all())
        n_i = n_ii = n_joint = 0
        for _, r in gk.sort_values("new_model").iterrows():
            others = d[(d.k == k) & (d.new_model == r.new_model) & ~d.gate_seed.astype(bool)]
            a = cond_i(r.gap_v3_vs_cmp, r.saving_v3_vs_cmp)
            b = cond_ii(r.gap_v3_vs_v2, r.saving_v3_vs_v2, int(r.n_tasks_decision_differs_v3_v2))
            n_i, n_ii, n_joint = n_i + a, n_ii + b, n_joint + (a and b)
            per_model.append({"k": k, "new_model": r.new_model, "k_reached": bool(r.k_reached),
                              "gap_v3_vs_cmp": r.gap_v3_vs_cmp, "saving_v3_vs_cmp": r.saving_v3_vs_cmp,
                              "gap_v3_vs_v2": r.gap_v3_vs_v2, "saving_v3_vs_v2": r.saving_v3_vs_v2,
                              "n_tasks_decision_differs_v3_v2": int(r.n_tasks_decision_differs_v3_v2),
                              "meets_i": a, "meets_ii": b, "counts": a and b,
                              "seeds_other_meet_i": int(sum(cond_i(o.gap_v3_vs_cmp, o.saving_v3_vs_cmp)
                                                            for o in others.itertuples())),
                              "seeds_other_meet_ii": int(sum(cond_ii(o.gap_v3_vs_v2, o.saving_v3_vs_v2,
                                                                     o.n_tasks_decision_differs_v3_v2)
                                                             for o in others.itertuples())),
                              **labels_for(r, others)})
        per_k[k] = {"reached": reached, "n_models": int(len(gk)), "n_meet_i": int(n_i),
                    "n_meet_ii": int(n_ii), "n_count_joint": int(n_joint),
                    "holds": bool(reached and n_joint >= MIN_MODELS),
                    "separate_reading_holds": bool(reached and n_i >= MIN_MODELS and n_ii >= MIN_MODELS)}
    reached = [k for k in DP2_K_GRID if per_k[k]["reached"]]
    if not reached:
        verdict = "not reached"
    else:
        verdict = "yes" if any(per_k[k]["holds"] for k in reached) else "no"
    sep = ("not reached" if not reached else
           "yes" if any(per_k[k]["separate_reading_holds"] for k in reached) else "no")
    res = {"rule": "docs/research/S5_spec.md §6 (CLAIMS §3, A7)", "population": POP, "labels": LABELS,
           "arm": ARM, "posterior": "v3", "seed": "gate seed 0", "min_models": MIN_MODELS,
           "gap_floor_vs_kmatched": GAP_FLOOR, "tol": TOL, "k": per_k,
           "k_holding": [k for k in reached if per_k[k]["holds"]], "verdict": verdict,
           "separate_reading_not_the_rule": sep,
           "looks": "four looks (k = 10, 25, 50, 100), one verdict: a multiplicity, stated"}
    return res, pd.DataFrame(per_model)


def main():
    rows = pd.read_csv(OUT / "s5_e1_headline.csv")
    res, models = evaluate(rows)
    models.round(10).to_csv(OUT / "s5_dp2_models.csv", index=False, lineterminator="\n")
    (OUT / "s5_dp2.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
