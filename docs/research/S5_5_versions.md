# S5.5 versions log (development figures)

_Branch `s5-improve`, 2026-11-29. Every version built or traced in S5.5 is listed, including those not
kept (S0.7). All figures are development figures on the headline development split (195 tasks, 180
problems), `stats.dev_folds`, seeds 0–4, with seed 0 the gate seed. They are not results. The spec is
`docs/research/S5_5_spec.md` (§9 has the pins). Each figure names its output file in
`router/experiments/out/`._

## 1. I1: the extended margin grid (`s5_5_grid_*`)

**Grid.** `MS_EXT` = {0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30}. It covers v1 and v1 accept, and
v4 and v4 accept on the m trace at L = 2.0. The L trace at m = 0.02 is unchanged. Each point is
logged as its own version, named in S5's scheme (`router_v1_m0.15`, `router_v4_accept_m0.3`, …).

**v1 at the gate seed** (`s5_5_grid_points.csv`, `s5_5_knn_k5_table.csv`):

| m | Acceptance (escalate / accept) | Cost m$/task (escalate / accept) | Gap vs best single (lower bound) | SR2-eligible |
|---|---|---|---|---|
| 0, 0.01 | 85.13 / 85.13, 84.62 | 5.35 / 5.94, 5.90 | 0.00 (0.00) / 0.00, −0.51 (−1.55) | yes |
| 0.02, 0.05 | 84.62 | 5.28 / 5.18, 5.28 | −0.51 (−1.58) | yes |
| 0.10 | 84.10 | 4.95 | −1.03 (−2.59) | no |
| 0.15 | 73.33 | 3.05 | −11.79 (−16.92) | no |
| 0.20 | 70.77 | 1.43 | −14.36 (−21.28) | no |
| 0.30 | 71.28 | 0.53 | −13.85 (−21.69) | no |

- In both modes, every m ≥ 0.10 point has its lower bound below −2.
- From m = 0.10 to m = 0.15, acceptance falls by 10.77 points at the gate seed. Across seeds, the
  m = 0.15 point ranges from 73.33 to 77.44.
- No new grid point is SR2-eligible in any mode at the gate seed.

**v4 against v1 on the extended traces:**
- `router_v4` and `router_v4_accept` decide every task as v1 does in the same mode and at the same
  m, at every point and in every seed (`n_tasks_decision_differs_from_v1` = 0).
- The cheap-first ladder is not chosen at the new m points either.

**K4 (b), re-applied (`s5_5_grid_k4.csv`):** E4 (a)'s matching against `fixed_cascade_escalate`,
with v4's matched saving required to be strictly above v1's.

| Seed | v4 matched point (saving) | v1 matched point (saving) | Strictly above |
|---|---|---|---|
| 0 (gate) | `router_v4_m0`, 2.91% [2.64, 3.20] | `router_v1_m0`, 2.91% | no |
| 1–3 | `router_v4_m0`, 2.91% | `router_v1_m0`, 2.91% | no |
| 4 | `router_v4_m0`, 2.24% | `router_v1_m0`, 2.24% | no |

- v4 accept: −7.91% for both v4 accept and v1 accept in every seed.
- **Decision: v4 is not kept for list (a).** It runs in list (b) for C2.

## 2. I3: `router_v4_uacc` (escalate base; joint loss budget 2.0; outside C2) (`s5_5_uacc_*`)

**Fit diagnostics** (`s5_5_uacc_fits.csv`, m = 0.02, 25 fits):
- The accept classifier has rows in every headline family. In the gate seed's fold 0:
  - CRUXEval: 936 rows, 349 positive;
  - HumanEval completion: 32 rows, 27 positive;
  - HumanEval-X Python: 80 rows, 77 positive.

  So §9.2's stop condition (no CRUXEval rows) does not apply.
- t_acc* ∈ {0.65, 0.70, 0.75}.
- loss_acc is between −0.64 and +1.92 points. A negative value means that accepting raised the
  training success rate. The rescue threshold t is between 0.67 and 1.000000001.
- The uacc ladder is chosen by Rule A in 0–2 groups per fold: in 9 of 25 fits at m = 0.02.
- Accepted UNKNOWNs on scored tasks per fold: 0–13.

**Figures (gate seed; `s5_5_uacc_points.csv`):**

| Version | Acceptance | Cost m$/task | Tasks differing from v1 | Gap vs best single (lower bound) | Eligible |
|---|---|---|---|---|---|
| `router_v4_uacc_m0` | 85.13 | 5.35 | 0 | 0.00 (0.00) | yes |
| `router_v4_uacc_m0.01` | 84.62 | 5.28 | 3 | −0.51 (−1.58) | yes |
| `router_v4_uacc` (m 0.02) | 81.03 | 5.13 | 58 | −4.10 (−6.84) | no |
| `router_v4_uacc_m0.05` | 79.49 | 4.80 | 72 | −5.64 (−9.14) | no |
| `router_v4_uacc_m0.1` | 80.51 | 4.80 | 58 | −4.62 (−7.69) | no |
| `router_v4_uacc_m0.15` … `_m0.3` | as v1 at m 0.15–0.30 | | 0 | | no |
| `router_v4_uacc_ladder` (forced, m 0.02) | 79.49 | 4.80 | 72 | −5.64 (−9.14) | no |

Across seeds, `router_v4_uacc` at m = 0.02 has acceptance 81.03 to 84.62, and up to 62 tasks differ
from v1.

**K5 (d), gate seed:**
- the cheapest eligible uacc point is `router_v4_uacc_m0.01` at 5.281 m$/task;
- v1's cheapest eligible point is `router_v1` (m = 0.02), also at 5.281;
- not strictly cheaper, so **not kept**.

| Seed | uacc cheapest eligible point | v1 cheapest eligible point | Kept |
|---|---|---|---|
| 1 | m0 at 5.345 | 5.324 | no |
| 2 | m0.02 at 5.209 | 5.209 | no |
| 3 | m0 at 5.345 | 5.298 | no |
| 4 | m0 at 5.382 | 5.382 | no |

**Checks:**
- garbage scores and costs on the scored fold leave the decisions unchanged (toy and real data);
- it never reads a true label (toy);
- the one-sided shuffled-label check passes at the gate seed: shuffled mean 47.26 [43.55, 50.96]
  against Random's 50.38 (`s5_5_uacc_shuffled.csv`).

## 3. I4: `router_v4_pool` and `router_v4_pool_accept` (`s5_5_pool_*`)

**Fit diagnostics** (`s5_5_pool_fits.csv`, m = 0.02):
- Pool decision rows per fold: 70–89 in escalate mode (at least 94.3% positive) and 46–63 in
  accept mode (at least 91.3% positive).
- Headline training rows, scored out of fold: 21–33 per fold (escalate) and 0–17 (accept).
- t: 0.963–0.979 (escalate) and 0.951–1.0 (accept).
- Out-of-fold give-ups on headline training rows: 3–5 (escalate) and 0–12 (accept).
- No scored task gives up at m = 0.02.

**Scored tasks:**
- At m = 0.05 on the gate seed, `router_v4_pool_m0.05` gives up on 3 tasks: acceptance 83.08,
  gap −2.05 (lower bound −4.62), not eligible.
- Every other point decides every task as v1 does in every seed.

**K5 (d):**

| Family | Cheapest eligible point vs v1's, gate seed | Seeds 1–4 | Kept |
|---|---|---|---|
| `router_v4_pool` | `router_v4_pool` at 5.281; v1's `router_v1` at 5.281 (equal) | equal costs in every seed | no |
| `router_v4_pool_accept` | 5.178, equal to `router_v1_accept` | equal costs in every seed | no |

**Checks:**
- garbage scores and costs, and true labels (toy); garbage on real data;
- no scored-fold problem reaches the classifier or its calibration (toy test);
- one-sided shuffled-label check passes: escalate 46.56 [43.40, 49.73], accept 46.67 [43.47, 49.87],
  against 50.38.

**I4' (chosen after the development figures, as ruled):** `router_v4` as built stays C2's v4.
`router_v4_pool` is not kept, and on the headline it differs from v1 only at one non-eligible point.
No CLAIMS text is needed.

## 4. I7: `router_v1_knn` and `router_v1_knn_accept` (`s5_5_knn_*`)

- **λ:** the out-of-fold Brier score chose λ = ∞ (w = 0, which is v1) in every fit of every seed.
  Fold 0 of the gate seed:

  | λ | 0 | 2.5 | 10 | 40 | ∞ |
  |---|---|---|---|---|---|
  | Brier sum | 290.69 | 260.40 | 227.55 | 209.81 | 206.38 |

  The K = 10 neighbours' outcomes predict the menu columns' training outcomes worse than the shrunk
  group table.
- **Figures:** every point decides every task as v1 does in every seed.
- **K5 (d):** equal costs; **not kept**.
- **Checks:** garbage, true label and one-sided shuffled pass (46.56 and 46.67 against 50.38).

## 5. Keep decisions (gate seed decides)

| Rule | Version | Decision |
|---|---|---|
| K2 (d) | v2 (`router_v2_noisy_n6`) | kept as S7's onboarding layer ("always built"). Measured under (a): it does not beat A0, 1 of 2,880 E1 rows in A7's shape (`s5_5_cp1_keep_v2.csv`) |
| v3 | `router_v3_*` | out of list (a) (DP2 no); S7 ablation |
| K4 (b) | v4, v4 accept | not kept (equal matched savings in every seed, extended traces) |
| I1 | m ∈ {0.15, 0.20, 0.30} | joins v1's grid in list (a), no keep test (§1.4); none is SR2-eligible on the development split |
| K5 (d) | `router_v4_uacc` | not kept (cheapest eligible point equal to v1's) |
| K5 (d) | `router_v4_pool`, `router_v4_pool_accept` | not kept (equal) |
| K5 (d) | `router_v1_knn`, `router_v1_knn_accept` | not kept (equal; λ = ∞ throughout) |

**List (a)** is therefore `router_v1` and `router_v1_accept` over `MS_EXT`: 16 candidates, as in
`s7_frozen.json`. Under L3 the versions not kept are not run in S7.

## 6. The dry run of S7.1 (`s5_5_dryrun_*`)

The pipeline:
- reads `s7_frozen.json` through `s7_run.load` and `s7_run.dev_dry_run`;
- runs `stats.cross_fit(dev=True)` with SR2 (`selection.make_rule`) and the references `best_single`
  and `cellbest_pred`, fitted inside every inner training set;
- covers the headline development split, seeds 0–4. The development folds stand in for the outer
  folds.

The cell predictor is refitted per training set (S4 P2 (a)), because the development split is the
scored population here. No evaluation task is read (`s5_5_dryrun.json`).

**Selection** (`s5_5_dryrun_selection.csv`, `s5_5_dryrun_tables.csv`):
- 25 (seed, outer fold) cells; 0 fallbacks;
- 4–10 eligible candidates per cell, out of 16.

| Chosen | Cells |
|---|---|
| `router_v1_accept_m0.05` | 9 |
| `router_v1_m0` | 7 |
| `router_v1_m0.05` | 6 |
| `router_v1_m0.1` | 2 |
| `router_v1` | 1 |

No point with m ≥ 0.15 is chosen.

**The S0.3 quantities on the selected procedure's outer-fold scores** (`s5_5_dryrun_gate.csv`;
2,000-resample cluster CIs at the gate seed; a development stand-in, not the gate):

| Seed | Against | Acceptance (comparator) | Gap [CI] | Saving [CI] |
|---|---|---|---|---|
| 0 | best single | 84.62 (85.13) | −0.51 [−1.58, 0.00] | 12.07% [6.79, 17.79] |
| 0 | CellBest-pred | 84.62 (84.62) | 0.00 [0.00, 0.00] | −0.88% [−4.95, 1.88] |
| 1–4 | best single | 84.10–84.62 | −1.03 to −0.51 | 9.79% to 12.61% |
| 1–4 | CellBest-pred | | −0.51 to 0.00 | −2.47% to +0.11% |

At the gate seed:
- condition (a) (saving lower bound ≥ 20%) does not hold;
- condition (b) holds;
- condition (c)'s saving (lower bound > 0) does not hold, and its gap holds.

**Reproducibility:** every `s5_5_dryrun_*` file is byte-identical over two runs.
