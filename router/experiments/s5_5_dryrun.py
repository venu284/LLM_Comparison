"""The dry run of the nested S7.1 pipeline on the development split (docs/research/S5_5_spec.md §4,
§9.5, §9.7; brief checkpoint 2, step 4).

It reads the freeze manifest through the S7 entry point (`s7_run.load`, `s7_run.dev_dry_run`) and
runs `stats.cross_fit(dev=True)` on the headline development split (195 tasks), seeds 0-4. The
development folds (`stats.dev_folds`) stand in for the outer folds. For each outer fold:
- SR2 chooses from list (a) on the four inner folds, against `best_single` and `cellbest_pred`
  fitted in the same inner training sets (stream 46, keyed by outer fold);
- the chosen candidate is refitted on the four folds and scores the held-out fold once;
- the references are refitted there too.

The cell predictor is refitted in every training set (S4 P2 (a)), because the development split is
the scored population here. The frozen S2.5 predictor was trained on it.

The S0.3 quantities (CLAIMS §1.1) are computed on the selected procedure's outer-fold scores:
paired gaps and savings against the best single model and CellBest-pred, with 2,000-resample cluster
CIs (`stats.gate_interval`) on the gate seed and point estimates on seeds 1-4. They are a
development stand-in for the pipeline's output, not the gate.

Writes `router/experiments/out/s5_5_dryrun_{selection,tables,scores,gate}.csv` and
`s5_5_dryrun.json` (the manifest's sha256, the task-id sha256, and a check that no evaluation task
was read).

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_5_dryrun
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from router.baselines import embeddings
from router.experiments import s7_run
from router.experiments.s4_v1 import inputs
from router.experiments.s5_e2 import context
from router.settings import C_GAP, C_SAVING, GATE_GAP, GATE_SAVING, REPO_ROOT
from router.sim import stats

OUT = REPO_ROOT / "router" / "experiments" / "out"
POP = "headline"


def gate_rows(seed: int, res: stats.CrossFitResult, problems: pd.Series) -> list[dict]:
    sel = res.scores
    rows = []
    for ref in ("best_single", "cellbest_pred"):
        r = res.reference_scores[res.reference_scores.reference == ref].loc[sel.index]
        f = pd.DataFrame({"a_x": sel["accepted"].astype(float), "a_r": r["accepted"].astype(float),
                          "c_x": sel["cost_usd"].astype(float), "c_r": r["cost_usd"].astype(float)})
        gap_s = stats.mean_diff("a_x", "a_r")
        sav_s = stats.saving_pct("c_x", "c_r")
        one = np.ones(len(f))
        row = {"seed": seed, "gate_seed": seed == stats.GATE_SEED, "comparator": ref,
               "n_tasks": len(f), "acceptance": 100 * float(f.a_x.mean()),
               "comparator_acceptance": 100 * float(f.a_r.mean()),
               "cost_musd_per_task": 1e3 * float(f.c_x.mean()),
               "comparator_cost_musd_per_task": 1e3 * float(f.c_r.mean()),
               "gap": gap_s(f, one), "saving": sav_s(f, one)}
        if seed == stats.GATE_SEED:
            cl = problems.reindex(f.index)
            g = stats.gate_interval(f, gap_s, cl)
            s = stats.gate_interval(f, sav_s, cl)
            row.update(gap_lo=g.lo, gap_hi=g.hi, saving_lo=s.lo, saving_hi=s.hi)
            if ref == "best_single":
                row["condition_a_saving_lo_ge_20"] = bool(s.lo >= GATE_SAVING)
                row["condition_b_gap_lo_ge_minus2"] = bool(g.lo >= GATE_GAP)
            else:
                row["condition_c_saving_lo_gt0"] = bool(s.lo > C_SAVING)
                row["condition_c_gap_lo_ge_minus2"] = bool(g.lo >= C_GAP)
        rows.append(row)
    return rows


def run() -> tuple[dict, dict]:
    embeddings.verify()
    manifest, raw = s7_run.load()
    d = inputs()
    m = d["mats"][POP]
    pool = d["mats"]["all_eligible"]
    problems = d["problems"]
    if stats.touches_evaluation_population(m.tasks, pd.DataFrame({"task_id": m.tasks,
                                                                  "problem_id": problems.reindex(m.tasks)})):
        raise AssertionError("the dry run population holds an evaluation task")
    sel, tables, scores, gate = [], [], [], []
    for seed in stats.SEEDS:
        ctx = context(d, seed)
        res = s7_run.dev_dry_run(manifest, m, ctx, seed, pool)
        assert res.dev and res.frozen_tag is None
        for k in sorted(res.selected):
            rec = res.selection[k]
            sel.append({"seed": seed, "gate_seed": seed == stats.GATE_SEED, "outer_fold": k,
                        "chosen": res.selected[k], "fallback": rec["fallback"],
                        "n_eligible": rec["n_eligible"], "n_candidates": len(rec["table"])})
            tables.append(rec["table"].assign(seed=seed, outer_fold=k))
        sc = res.scores[["outer_fold", "candidate", "accepted", "cost_usd"]].copy()
        rs = res.reference_scores
        for ref in ("best_single", "cellbest_pred"):
            x = rs[rs.reference == ref].loc[sc.index]
            sc[f"{ref}_accepted"] = x["accepted"].to_numpy()
            sc[f"{ref}_cost_usd"] = x.cost_usd.to_numpy()
        scores.append(sc.assign(seed=seed).rename_axis("task_id").reset_index().sort_values("task_id"))
        gate += gate_rows(seed, res, problems)
    tab = pd.concat(tables)
    tab = tab[["seed", "outer_fold"] + [c for c in tab.columns if c not in ("seed", "outer_fold")]]
    sco = pd.concat(scores)
    sco = sco[["seed", "task_id"] + [c for c in sco.columns if c not in ("seed", "task_id")]]
    info = {"spec": "docs/research/S5_5_spec.md §9.5, §9.7",
            "manifest": s7_run.MANIFEST_REL, "manifest_sha256": s7_run.sha256_bytes(raw),
            "population": POP, "n_tasks": len(m),
            "task_ids_sha256": hashlib.sha256("\n".join(sorted(m.tasks)).encode()).hexdigest(),
            "evaluation_tasks_read": 0, "seeds": list(stats.SEEDS), "gate_seed": stats.GATE_SEED,
            "list_a": [e["name"] for e in manifest["list_a"]],
            "cell_predictor": "refitted per training set (S4 P2 (a)); the development split is the "
                              "scored population, so the frozen S2.5 predictor is not used here",
            "fallbacks": int(sum(r["fallback"] for r in sel))}
    return info, {"selection": pd.DataFrame(sel), "tables": tab, "scores": sco,
                  "gate": pd.DataFrame(gate)}


def main() -> None:
    info, out = run()
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        df.round(10).to_csv(OUT / f"s5_5_dryrun_{k}.csv", index=False, lineterminator="\n")
    (OUT / "s5_5_dryrun.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(out["selection"].to_string(index=False))
    print(out["gate"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
