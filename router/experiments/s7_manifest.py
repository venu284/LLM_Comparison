"""Builds the freeze manifest `router/experiments/s7_frozen.json` (docs/research/S5_5_spec.md §9.7)
from the rulings and the committed keep-rule outputs. The build is deterministic. The JSON's sha256 is
stated in `docs/research/S7_frozen.md`.

Inputs read:
- the K4 (b) verdict: `out/s5_5_grid_k4.csv`, gate seed;
- the K5 (d) verdicts: `out/s5_5_{uacc,pool,knn}_k5.csv`, gate seed;
- `router/sim/selection.py` (sha256) and the commit that added it;
- the S2.5 cell predictor's fingerprint (`s7_run.cell_predictor_fingerprint`);
- the views' task labels, for the cell predictor's mode per population (`by_population`);
- the MiniLM pin.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s7_manifest
"""

from __future__ import annotations

import hashlib
import json
import subprocess

import pandas as pd

from router.baselines import embeddings
from router.baselines.run import default_baselines
from router.experiments.s5_5_grid import MS_EXT
from router.settings import (CI_LEVEL, GATE_SEED, N_BOOT, N_BOOT_GATE, N_FOLDS, N_INNER_FOLDS,
                             N_SEEDS, REPO_ROOT)
from router.sim import selection

OUT = REPO_ROOT / "router" / "experiments" / "out"
SELECTION_PATH = "router/sim/selection.py"
S7_STREAMS = {"s7_e1_random": 40, "s7_e1_stratified": 41, "s7_e1_variant": 42, "s7_probe_draw": 43,
              "s7_e3_noise": 44, "s7_label_shuffle": 45, "s7_select_boot": 46}
S7_POPULATIONS = {              # code view name -> R10 label and what S7 scores there
    "headline": {"r10_view": "headline (the gate's population)",
                 "uses": ["S0.3 gate (the selected procedure)", "SC2", "E1 on the headline", "E2", "E3",
                          "C2", "the price and verifier-cost sweeps", "CRUXEval >= 0.8 sensitivity"]},
    "sensitivity": {"r10_view": "sensitivity",
                    "uses": ["R10 view beside the gate", "E1 on sensitivity"]},
    "all_eligible": {"r10_view": "all_tasks",
                     "uses": ["R10 view beside the gate", "E1 on all_eligible"]},
}
CANDIDATE_FAMILIES = {          # K5 (d) family -> (constructor, mode, candidate file)
    "v4_uacc": ("RouterV4Uacc", "escalate", "uacc"),
    "v4_pool": ("RouterV4Pool", "escalate", "pool"),
    "v4_pool_accept": ("RouterV4Pool", "accept", "pool"),
    "v1_knn": ("RouterV1KNN", "escalate", "knn"),
    "v1_knn_accept": ("RouterV1KNN", "accept", "knn"),
}


def _models() -> list:
    from router.experiments.s4_v1 import inputs
    return list(inputs()["mats"]["headline"].models)


def _git(*args) -> str:
    return subprocess.run(["/usr/bin/git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def _name(constructor: str, params: dict) -> str:
    from router.experiments.s7_run import CONSTRUCTORS
    from router.core.v4_variants import RouterV4Pool
    kw = dict(params)
    if CONSTRUCTORS[constructor] is RouterV4Pool:
        kw["pool"] = None
    return CONSTRUCTORS[constructor](**kw).name


def entry(family: str, constructor: str, params: dict) -> dict:
    return {"family": family, "constructor": constructor, "params": params,
            "name": _name(constructor, params)}


def k5_verdicts() -> dict:
    out = {}
    for cand in ("uacc", "pool", "knn"):
        k = pd.read_csv(OUT / f"s5_5_{cand}_k5.csv")
        for r in k[k.gate_seed].itertuples():
            out[r.family] = bool(r.kept_k5d)
    return out


def k4_verdict() -> dict:
    k = pd.read_csv(OUT / "s5_5_grid_k4.csv")
    g = k[k.gate_seed]
    return {r.family: bool(r.v4_saving_strictly_above_v1) for r in g.itertuples()}


def list_a(k5: dict, k4: dict) -> list[dict]:
    out = []
    for fam, mode in (("v1", "escalate"), ("v1_accept", "accept")):
        out += [entry(fam, "RouterV1", {"mode": mode, "margin": m}) for m in MS_EXT]
    for fam, mode in (("v4", "escalate"), ("v4_accept", "accept")):
        if k4.get(fam):
            out += [entry(fam, "RouterV4", {"mode": mode, "margin": m}) for m in MS_EXT]
    for fam, (ctor, mode, _) in CANDIDATE_FAMILIES.items():
        if k5.get(fam):
            params = (lambda m: {"margin": m}) if ctor == "RouterV4Uacc" else \
                (lambda m: {"mode": mode, "margin": m})
            out += [entry(fam, ctor, params(m)) for m in MS_EXT]
    names = [e["name"] for e in out]
    assert len(names) == len(set(names))
    return out


def list_b(k5: dict, c2_v4: str) -> list[dict]:
    v1 = [entry(f, "RouterV1", {"mode": md, "margin": m})["name"]
          for f, md in (("v1", "escalate"), ("v1_accept", "accept")) for m in MS_EXT]
    v4 = []
    for md in ("escalate", "accept"):
        v4 += [entry("v4", "RouterV4", {"mode": md, "margin": m})["name"] for m in MS_EXT]
        v4 += [entry("v4", "RouterV4", {"mode": md, "max_loss": L})["name"] for L in (0.5, 1.0, 4.0)]
    kept = [f for f, v in k5.items() if v]
    return [
        {"item": "the selected procedure", "versions": ["per-fold SR2 selection from list (a)"],
         "population": "headline complete case (gate); sensitivity and all_eligible views beside (R10)",
         "serves": "S0.3 gate; SC2"},
        {"item": "v1 traces", "versions": v1, "population": "headline", "serves": "C2 (A9); E2"},
        {"item": "v4 traces", "versions": sorted(set(v4), key=v4.index), "population": "headline",
         "serves": "C2 (O19, A9); E2", "c2_v4": c2_v4},
        {"item": "forced ladder and references",
         "versions": ["router_v4_ladder", "router_v4_ladder_accept", "router_v4_ladder_L0.5",
                      "router_v4_ladder_L1", "router_v4_ladder_L4", "router_v4_ladder_accept_L0.5",
                      "router_v4_ladder_accept_L1", "router_v4_ladder_accept_L4",
                      "ladder_perfect_truncation", "ladder_perfect_truncation_accept",
                      "ladder_untruncated", "ladder_untruncated_accept"],
         "population": "headline", "serves": "C2's shortfall rule (A9 (2))"},
        {"item": "E1", "versions": ["router_v2_noisy_n6_gt_probes", "router_v2_noisy_n6_verifier",
                                     "router_v3_gt_probes", "router_v3_verifier"],
         "arms": "A0-A3; A1 and A2 at k in {10, 25, 50, 100}; A3 at caps 10-100; KMatchedGiven (A1, A2); "
                 "k-matched DimensionBest at the realised k (A3)",
         "population": "headline, sensitivity, all_eligible; one task per problem per seed",
         "serves": "C1, SC1; v3 as the ablation (DP2 no); v2 (N6) is the onboarding layer (K2 (d))"},
        {"item": "E3", "versions": ["router_v1", "router_v1_accept", "router_v4", "router_v4_accept",
                                     "ruleA_escalate_pred", "fixed_cascade_accept",
                                     "fixed_cascade_escalate", "best_single"],
         "population": "headline; real mask (main), all-signal variant", "serves": "SC3"},
        {"item": "R2 and S2 baselines", "versions": [b.name for b in default_baselines(_models())],
         "population": "every population scored", "serves": "R2; C2's bar ruleA_escalate_pred (O19)"},
        {"item": "released ACRouter", "versions": ["acrouter_released"],
         "population": "headline evaluation tasks it covers, labelled as a subset",
         "serves": "R2 (reproduction context)"},
        {"item": "kept S5.5 candidates (K5 (d))", "versions": kept,
         "population": "headline", "serves": "list (a) families; logged versions"},
    ]


def by_population(predictor_cells: list) -> dict:
    """The cell-predictor field per population S7 scores (S5.5 spec, change log 2026-11-30). The
    mode is `frozen` exactly when every cell of the population's view is one of the frozen
    predictor's cells, and `refit_per_training_fold` (P2 (a)) otherwise. The cells are read from
    the views' task labels (dimension and family); no outcome is read."""
    from router.baselines.common import true_cells
    from router.data.audit import build_views, load_release
    from router.experiments.s7_run import FROZEN, REFIT
    views = build_views(load_release())
    out = {}
    for name, meta in S7_POPULATIONS.items():
        cells = sorted(set(true_cells(views[name])))
        outside = [c for c in cells if c not in predictor_cells]
        out[name] = {**meta, "n_cells": len(cells), "cells_outside_predictor": outside,
                     "mode": REFIT if outside else FROZEN}
    return out


def build(c2_v4: str = "router_v4") -> dict:
    from router.experiments.s7_run import cell_predictor_fingerprint
    k5, k4 = k5_verdicts(), k4_verdict()
    fp = cell_predictor_fingerprint()
    sel_src = (REPO_ROOT / SELECTION_PATH).read_bytes()
    added = _git("log", "--diff-filter=A", "--format=%H", "--", SELECTION_PATH).splitlines()
    return {
        "manifest": "S7 freeze manifest (docs/research/S5_5_spec.md §9.7; docs/research/S7_frozen.md)",
        "spec": "docs/research/S5_5_spec.md",
        "list_a": list_a(k5, k4),
        "list_b": list_b(k5, c2_v4),
        "keep_decisions": {"K2": "(d) v2 (N6) kept as the onboarding layer; v2 does not beat A0 on "
                                 "the development split (1 of 2,880 E1 rows in A7's shape)",
                           "K4_b_gate_seed": k4, "K5_d_gate_seed": k5,
                           "I4_prime_c2_v4": c2_v4},
        "selection_rule": {
            "rule": "SR2", "module": "router.sim.selection", "factory": "make_rule",
            "path": SELECTION_PATH, "sha256": hashlib.sha256(sel_src).hexdigest(),
            "commit": added[-1] if added else None,
            "stream": {"name": "s7_select_boot", "id": 46,
                       "key": "outer fold index (0-4); 100 is K5 (d)'s"},
            "n_boot": N_BOOT, "ci_level": CI_LEVEL, "threshold_points": selection.THRESHOLD,
            "tolerance": selection.TOL,
            "eligibility": "lower bound of the 95% cluster-bootstrap interval of the paired gap "
                           "against best_single and against cellbest_pred, both >= -2 (inner scores)",
            "choice": "lowest cost per task among eligible; ties: higher acceptance, manifest order, name",
            "fallback": "(a) highest acceptance; ties: lower cost, manifest order, name; flagged",
            "references": [{"name": "best_single", "constructor": "BestSingle"},
                           {"name": "cellbest_pred", "constructor": "CellBest", "args": ["pred"]}]},
        "settings": {
            "seeds": list(range(N_SEEDS)), "gate_seed": GATE_SEED, "n_boot_gate": N_BOOT_GATE,
            "n_boot": N_BOOT, "n_outer_folds": N_FOLDS, "n_inner_folds": N_INNER_FOLDS,
            "outer_folds": "splits.csv fold_seed{s} (by problem); inner folds = the other outer folds (O7)",
            "complete_case": True, "gate_population": "headline (S0.11)",
            "views_beside": ["all_tasks", "sensitivity"],
            "cruxeval_lenient_sensitivity": "fitted under S0.1, scored with CRUXEval >= 0.8",
            "sweeps": {"price_factors": [0.5, 2.0], "verifier_factors": [10.0, 100.0],
                       "seed": GATE_SEED, "selection": "redone in every sweep run (S7a (a))"},
            "e1": "S5 spec §5, §12.3 with A5, A6, A8, populations restricted to splits.EVAL",
            "e2": "S5 spec §7, §13.3; E4 (a) matching; C2 by CLAIMS C2 with A9",
            "e3": "S5 spec §8, §13.4",
            "router_v4_pool_pool": "all_eligible evaluation population, outer training folds only",
        },
        "streams": S7_STREAMS,
        "streams_unchanged_from_s2": {"probe_draw": 3, "random_baseline": 5, "bootstrap_task": 6,
                                      "bootstrap_cluster": 7, "tie_break": 8, "route_mixture": 10},
        "baselines": [b.name for b in default_baselines(_models())] + ["acrouter_released"],
        "cell_predictor": {**fp,
                           "training_population": "headline development split (S2.5; user decision 2026-11-21)",
                           "readers": "every policy fitted on the population's context that reads "
                                      "predicted cells (cells.fit_predictor): v1 and v1 accept (list "
                                      "(a) and the traces), v2 and v3 (E1, through v1's fit_parts), "
                                      "v4, v4 accept and the forced ladder (through v1's fit_parts), "
                                      "and every _pred comparator (cellbest_pred, the _pred Rule A/B "
                                      "tables, zero_loss_pred)",
                           "by_population": by_population(fp["cells"])},
        "embedding": {"repo": embeddings.MINILM_REPO, "revision": embeddings.MINILM_REVISION,
                      "files_sha256": dict(embeddings.MINILM_SHA256),
                      "loading": "safetensors only, trust_remote_code=False, offline"},
        "outputs": ["router/experiments/out/s7_*"],
    }


def write(obj: dict) -> bytes:
    raw = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()
    (REPO_ROOT / "router" / "experiments" / "s7_frozen.json").write_bytes(raw)
    return raw


if __name__ == "__main__":
    import sys
    raw = write(build(*sys.argv[1:2]))
    print(hashlib.sha256(raw).hexdigest())
