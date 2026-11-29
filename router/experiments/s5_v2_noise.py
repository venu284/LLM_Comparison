"""S5 checkpoint 1: router v2 with noise-aware verdict updates (`router_v2_noisy`), on the S4
protocol, beside the exact-verdict v2 (`router_v2_exact_verdicts`, S4's `router_v2`)
(docs/research/S5_spec.md §1.8; plan §2 item 3, S4.2).

The protocol is `s4_v2.run` unchanged: three populations (S4 spec §2, P1 (b)), seeds 0-4,
`stats.dev_folds`, all 8 models left out in turn, both pairings, the same probe stream (21), so the
noisy and exact v2 get the same folds and probes. Comparators: k = 0, k-matched DimensionBest at
the noisy v2's k (A5 label mix), k = inf. Added per row:
- the exact v2 on the same row (rerun here; its acceptance and cost equal `out/s4_v2_seeds.csv`,
  checked at the end of the run), and the paired gap and saving of noisy against exact, with paired
  cluster-bootstrap CIs on the gate seed;
- the evidence: posterior updates from exact outcomes, from noisy verdicts, and verdicts that
  updated nothing (uninformative), summed over folds and groups; the same for the exact v2;
- stops of the exact v2 beside the noisy v2's.
The fitted verifier rates per (population, seed, held-out model, pairing, fold, group) go to
`s5_v2_noise_rates.csv`.

Development figures, not results.

The N6 version (S5 spec §1.4, ruled 2026-11-26; `router_v2_noisy_n6`) is the same run at the level
`group_shrunk_n6`, written to its own files (`s5_v2_noise_n6_*`); its evidence adds the verdicts
that updated nothing because the fit's rates are undefined (`n_rate_undefined`). The first version's
files and columns are unchanged.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_v2_noise [--n6]
Writes router/experiments/out/s5_v2_noise_seeds.csv, s5_v2_noise_seed0.csv,
s5_v2_noise_groups.csv, s5_v2_noise_rates.csv and s5_v2_noise.json (with --n6: s5_v2_noise_n6_*).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from router.baselines.run import run_dev
from router.core.noise import N6
from router.core.policy import RouterV2
from router.experiments import s4_v2
from router.experiments.s2_baselines import compare
from router.settings import REPO_ROOT
from router.sim import metrics, stats

OUT = REPO_ROOT / "router" / "experiments" / "out"
LEVEL = "group_shrunk"                     # S5 spec §1.4, N2 (c) (ruled 2026-11-26)
EVIDENCE = ("n_updates_exact", "n_updates_noisy", "n_uninformative")
EVIDENCE_N6 = EVIDENCE + ("n_rate_undefined",)
GROUP_KEYS = s4_v2.GROUP_KEYS + EVIDENCE


def make(M: str, labels: str, level: str = LEVEL) -> RouterV2:
    return RouterV2(M, labels, noise=level)


def _evidence(o: pd.DataFrame, keys=EVIDENCE) -> dict:
    gs = [g for f in o.attrs["fits"] for g in f["chosen"]["groups"].values()]
    out = {k: int(sum(g[k] for g in gs)) for k in keys}
    for s in ("stopped", "out_of_budget", "exploring"):
        out[f"groups_{s}"] = int(sum(g["state"] == s for g in gs))
    return out


def make_extra(rate_rows: list, keys=EVIDENCE):
    def extra(c: dict) -> dict:
        v2, m, ctx, folds = c["v2"], c["m"], c["ctx"], c["folds"]
        for f in v2.attrs["fits"]:
            vr = f["chosen"]["verifier_rates"]
            base = {"population": c["population"], "seed": c["seed"], "new_model": c["M"],
                    "labels": c["labels"], "fold": f["fold"], "level": vr["level"],
                    "pooled_false_pass": None if vr["pooled"] is None else vr["pooled"][0],
                    "pooled_false_reject": None if vr["pooled"] is None else vr["pooled"][1],
                    "kappa_f": vr["kappa_f"], "kappa_f_inf": vr["kappa_f_inf"],
                    "kappa_r": vr["kappa_r"], "kappa_r_inf": vr["kappa_r_inf"]}
            for g, d in vr["groups"].items():
                rate_rows.append({**base, "group": g, **d})
        ex = run_dev(RouterV2(c["M"], c["labels"]), m, ctx, folds, seed=c["seed"])
        r = {f"noisy_{k}": v for k, v in _evidence(v2, keys).items()}
        r.update({f"exact_{k}": v for k, v in _evidence(ex, keys).items()})
        r["exact_acceptance"] = metrics.acceptance(ex)
        r["exact_cost_musd_per_task"] = 1e3 * float(ex.cost_usd.mean())
        f = metrics.paired_frame(v2, ex, ("x", "r"))
        one = np.ones(len(f))
        r["gap_vs_exact"] = stats.mean_diff("accepted_x", "accepted_r")(f, one)
        r["saving_vs_exact"] = stats.saving_pct("cost_x", "cost_r")(f, one)
        r["n_tasks_decision_differs_from_exact"] = int(
            (v2[["action", "final_model", "n_calls"]] != ex[["action", "final_model", "n_calls"]])
            .any(axis=1).sum())
        if c["gate"]:
            cc = compare(v2, ex, c["problems"])
            r["gap_vs_exact_lo"], r["gap_vs_exact_hi"] = cc["gap_points"][1:]
            r["saving_vs_exact_lo"], r["saving_vs_exact_hi"] = cc["saving_pct"][1:]
        return r
    return extra


def check_exact_matches_s4(rows: pd.DataFrame) -> int:
    """The exact v2 rerun here equals S4's committed `s4_v2_seeds.csv` on every row (acceptance and
    cost per task). Returns the number of rows compared."""
    s4 = pd.read_csv(OUT / "s4_v2_seeds.csv")
    key = ["population", "seed", "new_model", "labels"]
    j = rows.merge(s4[key + ["acceptance", "cost_musd_per_task"]], on=key, suffixes=("", "_s4"))
    if len(j) != len(rows) or len(j) != len(s4):
        raise AssertionError(f"rows {len(rows)}, S4 rows {len(s4)}, matched {len(j)}")
    bad = j[(j.exact_acceptance.round(10) != j.acceptance_s4.round(10))
            | (j.exact_cost_musd_per_task.round(10) != j.cost_musd_per_task_s4.round(10))]
    if len(bad):
        raise AssertionError(f"exact v2 differs from S4 on {len(bad)} rows")
    return len(j)


def main(level: str = LEVEL):
    n6 = level == N6
    keys = EVIDENCE_N6 if n6 else EVIDENCE
    stem = "s5_v2_noise_n6" if n6 else "s5_v2_noise"
    rate_rows: list = []
    res, rows, seed0, groups = s4_v2.run(make=lambda M, lab: make(M, lab, level),
                                         extra=make_extra(rate_rows, keys),
                                         group_keys=s4_v2.GROUP_KEYS + keys)
    res["spec"] = "docs/research/S5_spec.md §1" + (", §1.4 N6" if n6 else "")
    res["noise_level"] = level
    res["exact_rows_matching_s4"] = check_exact_matches_s4(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.round(10).to_csv(OUT / f"{stem}_seeds.csv", index=False, lineterminator="\n")
    seed0.round(10).to_csv(OUT / f"{stem}_seed0.csv", index=False, lineterminator="\n")
    groups.round(10).to_csv(OUT / f"{stem}_groups.csv", index=False, lineterminator="\n")
    pd.DataFrame(rate_rows).round(10).to_csv(OUT / f"{stem}_rates.csv", index=False,
                                             lineterminator="\n")
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    g = rows[rows.gate_seed]
    print(g[["population", "new_model", "labels", "acceptance", "exact_acceptance", "gap_vs_exact",
             "saving_vs_exact", "noisy_n_updates_noisy", "noisy_n_uninformative",
             "noisy_groups_stopped", "exact_groups_stopped", "gap_vs_k0",
             "gap_vs_kmatched"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(N6 if "--n6" in sys.argv[1:] else LEVEL)
