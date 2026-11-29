"""S5 checkpoint 2: router v4 (v1's table plus the cheap-first ladder with the rescue classifier)
on the development split (docs/research/S5_spec.md §3, §12.2; rulings V3 (a), V4 (a), V5 (a)).

All eight models are known (no onboarding layer; it depends on DP2 and is not built in checkpoint
2). Populations, folds and seeds as `s4_v1` (S4 spec §2, P1 (b)): three populations, seeds 0-4,
`stats.dev_folds`; seed 0 is the gate seed. Policies: `router_v4` (escalate, C2's mode) and
`router_v4_accept`, beside `router_v1` and `router_v1_accept` and the S4 references
(`best_single`, `cellbest_pred` (S0.3(c)), `ruleA_escalate_pred` (C2's bar, O19),
`fixed_cascade_escalate`). Per (population, seed, policy): acceptance, cost, and paired
cluster-bootstrap CIs against each reference and against v1 in the same mode; the give-ups; per
fold, t, the groups whose ladder was chosen and the training give-ups (`s5_v4_fits.csv`). Gate seed:
every S2 metric (`s2_baselines.row`: CPAT at the best single model's acceptance, regret) and the
one-sided shuffled-label check for both v4 modes on each population (`N_SHUFFLES` shuffles).

Development figures, not results. The m and L traces are checkpoint 3 (E2).

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_v4
Writes router/experiments/out/s5_v4_seeds.csv, s5_v4_seed0.csv, s5_v4_fits.csv and s5_v4.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from router.baselines.cascade import FixedCascade
from router.baselines.common import ACCEPT, ESCALATE, Context, success
from router.baselines.lookup import CellBest, CellRule
from router.baselines.run import run_dev, shuffled_check_fails, shuffled_mean_interval
from router.baselines.static import BestSingle
from router.core.policy import RouterV1
from router.core.v4 import RouterV4
from router.experiments.s2_baselines import N_SHUFFLES, compare, row
from router.experiments.s4_v1 import POPULATIONS, REFS, inputs
from router.settings import N_BOOT, REPO_ROOT
from router.sim import metrics, stats

OUT = REPO_ROOT / "router" / "experiments" / "out"
V1_OF = {"router_v4": "router_v1", "router_v4_accept": "router_v1_accept"}


def policies():
    return [RouterV4(ESCALATE), RouterV4(ACCEPT), RouterV1(), RouterV1(mode=ACCEPT), BestSingle(),
            CellBest("pred"), CellRule("A", ESCALATE, "pred"), FixedCascade(ESCALATE)]


def shuffled(b, m, ctx, folds) -> dict:
    ok = success(m)
    rand_exp = 100 * float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    accs = [metrics.acceptance(run_dev(b, m, ctx, folds, seed=stats.GATE_SEED, shuffle_seed=k))
            for k in range(N_SHUFFLES)]
    mean, lo, hi = shuffled_mean_interval(accs)
    return {"policy": b.name, "n_shuffles": N_SHUFFLES, "shuffled_mean": mean,
            "shuffled_mean_lo": lo, "shuffled_mean_hi": hi, "random_expected": rand_exp,
            "one_sided_check": "fail" if shuffled_check_fails(lo, rand_exp) else "pass"}


def run():
    d = inputs()
    problems = d["problems"]
    res = {"spec": "docs/research/S5_spec.md §3, §12.2", "n_boot": N_BOOT,
           "seeds": list(stats.SEEDS), "gate_seed": stats.GATE_SEED, "references": REFS,
           "populations": {p: d["counts"][p] for p in POPULATIONS}, "shuffled": {}}
    seeds, seed0, fits = [], [], []
    for pop in POPULATIONS:
        m = d["mats"][pop]
        for seed in stats.SEEDS:
            gate = seed == stats.GATE_SEED
            ctx = Context(d["verifier"], content=d["content"], problem_of=problems, seed=seed)
            folds = stats.dev_folds(m.tasks, seed)
            outs = {p.name: run_dev(p, m, ctx, folds, seed=seed) for p in policies()}
            for name, o in outs.items():
                r = {"population": pop, "seed": seed, "gate_seed": gate, "policy": name,
                     "acceptance": metrics.acceptance(o),
                     "cost_musd_per_task": 1e3 * float(o.cost_usd.mean()),
                     "n_give_up": int((o.action == "give_up").sum())}
                refs = dict(REFS)
                if name in V1_OF:
                    refs["v1_same_mode"] = V1_OF[name]
                for tag, ref in refs.items():
                    if ref == name:
                        continue
                    f = metrics.paired_frame(o, outs[ref], ("x", "r"))
                    one = np.ones(len(f))
                    r[f"gap_vs_{tag}"] = stats.mean_diff("accepted_x", "accepted_r")(f, one)
                    r[f"saving_vs_{tag}"] = stats.saving_pct("cost_x", "cost_r")(f, one)
                    if gate:
                        c = compare(o, outs[ref], problems)
                        r[f"gap_vs_{tag}_lo"], r[f"gap_vs_{tag}_hi"] = c["gap_points"][1:]
                        r[f"saving_vs_{tag}_lo"], r[f"saving_vs_{tag}_hi"] = c["saving_pct"][1:]
                if name in V1_OF:
                    b = outs[V1_OF[name]].loc[o.index]
                    r["n_tasks_decision_differs_from_v1"] = int(
                        (o[["action", "final_model", "n_calls"]] != b[["action", "final_model", "n_calls"]])
                        .any(axis=1).sum())
                    for f in o.attrs["fits"]:
                        ch = f["chosen"]
                        fits.append({"population": pop, "seed": seed, "policy": name,
                                     "fold": f["fold"], "t": ch["t"], "kappa_q": ch["kappa_q"],
                                     "n_groups": len(ch["ladder_chosen"]),
                                     "n_groups_ladder_chosen": int(sum(ch["ladder_chosen"].values())),
                                     "groups_ladder_chosen": " ".join(
                                         g for g, x in sorted(ch["ladder_chosen"].items()) if x),
                                     "n_decision_rows": ch["n_decision_rows"],
                                     "n_train_give_up": ch["n_train_give_up"],
                                     "n_scored_give_up": len(ch["give_up"]),
                                     "table": json.dumps(f["table"], sort_keys=True)})
                seeds.append(r)
            if gate:
                floor = metrics.acceptance(outs["best_single"])
                refs = {tag: outs[ref] for tag, ref in REFS.items()}
                for name in ("router_v4", "router_v4_accept", "router_v1", "router_v1_accept"):
                    g0 = row(name, outs[name], {**refs, "v1_same_mode": outs.get(V1_OF.get(name))},
                             problems, floor, m)
                    seed0.append({"population": pop, **g0, "floor": floor})
                res["shuffled"][pop] = [shuffled(RouterV4(mode), m, ctx, folds)
                                        for mode in (ESCALATE, ACCEPT)]
    return res, pd.DataFrame(seeds), pd.DataFrame(seed0), pd.DataFrame(fits)


if __name__ == "__main__":
    res, seeds, seed0, fits = run()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds.round(10).to_csv(OUT / "s5_v4_seeds.csv", index=False, lineterminator="\n")
    seed0.round(10).to_csv(OUT / "s5_v4_seed0.csv", index=False, lineterminator="\n")
    fits.round(10).to_csv(OUT / "s5_v4_fits.csv", index=False, lineterminator="\n")
    (OUT / "s5_v4.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    g = seeds[seeds.gate_seed & seeds.policy.str.startswith("router_v4")]
    print(g[["population", "policy", "acceptance", "cost_musd_per_task", "n_give_up",
             "gap_vs_v1_same_mode", "saving_vs_v1_same_mode", "gap_vs_ruleA_escalate_pred",
             "saving_vs_ruleA_escalate_pred", "n_tasks_decision_differs_from_v1"]].round(2).to_string(index=False))
    print(json.dumps(res["shuffled"], indent=1))
