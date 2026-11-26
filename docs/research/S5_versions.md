# S5 router versions log (S0.7)

Every router version tried on the development split in S5, with its development numbers, including
versions that are discarded. Development figures, not results. Rules and definitions:
`docs/research/S5_spec.md`. Versions logged in `docs/research/S4_versions.md` stay there.

Common to every row unless stated: complete case (O2); the scored populations of S4 spec §2 under
P1 (b): headline 195 tasks / 180 problems / 3 families; all-eligible with an X13 record 459 / 355 /
13; sensitivity with an X13 record 279 / 244 / 6. Folds `stats.dev_folds(tasks, seed)`, fitted on
four folds and scored on the fifth. Seeds 0–4, gate seed 0; paired cluster-bootstrap 95% CIs over
problems (1,000 resamples). Gap in acceptance points, saving in percent of the reference's cost.
Leave-one-model-out results are per model, never pooled (R8).

## v2 with exact verdicts: `router_v2_exact_verdicts`

S4's `router_v2` (P9 (b), S4 spec §4.2) under its S5 name: every verifier verdict is read as the
truth. Its figures are in `S4_versions.md` ("v2 (2026-11-25)") and `out/s4_v2_*`, which stay
byte-identical; in code and in those outputs it keeps the names `router_v2_gt_probes` and
`router_v2_verifier` (`RouterV2(..., noise="exact")`, the default). In the S5 run below it is rerun
on the same rows as the reference, and its acceptance and cost equal `out/s4_v2_seeds.csv` on every
row (checked by the run).

Status: the S4 version; reference for `router_v2_noisy`.

## v2 with noisy verdicts (2026-11-26): `router_v2_noisy_gt_probes`, `router_v2_noisy_verifier`

S5 spec §1 with the recommendations N1 (a), N2 (c), N3 (a), N4 (a) (N5 governs v3 only), pending
rulings: two verifier error rates per training group (false pass f, false reject r), estimated on
the scored population's training folds from the 7 known models' signal-bearing cells and shrunk
toward the pooled rate with κ per rate by the ANOVA estimator; the per-(M, group) posterior is the
exact Beta mixture under the affine likelihood; a verdict with 1 − r − f ≤ 0 updates nothing.
Ground-truth probes stay exact. Everything else is `router_v2` (P9 (b), S4 spec §4.2): the same
folds, the same probe draws (stream 21), exploration, call cap and menu rule.

Source: `router/experiments/s5_v2_noise.py` (the `s4_v2` protocol with
`RouterV2(..., noise="group_shrunk")`, at commit `b3d04b2`); outputs
`out/s5_v2_noise_seeds.csv` (every row, with the exact v2 rerun beside it), `s5_v2_noise_seed0.csv`
(all S2 metrics, gate seed), `s5_v2_noise_groups.csv` (one row per group and fold, with the evidence
counts), `s5_v2_noise_rates.csv` (the fitted rates per fold and group) and `s5_v2_noise.json`. The
exact v2 rerun equals `out/s4_v2_seeds.csv` in acceptance and cost on all 240 rows (checked by the
script).

**Against the exact-verdict v2, same rows (240: 3 populations × 5 seeds × 8 held-out models × 2
pairings).**
- **Acceptance:** equal in 239 of 240 rows. The other is all-eligible, Qwen3-Max held out, seed 3,
  verifier pairing: 72.11 against 72.33 (−0.22 points, one task).
- **Decisions:** differ on 33 tasks in 25 rows, all in the verifier pairing (24 rows on
  all-eligible, 1 on the headline: kimi-k2.5, seed 0, one task). None in the `gt_probes` pairing.
- **Cost:** per task −0.009 to +0.030 m$ against the exact v2; saving against it −0.54% to +0.19%.
- **Gate seed, paired cluster-bootstrap CIs:** the gap is 0.00 [0.00, 0.00] in all 48 rows; the
  saving's CI lies within [−0.03%, 0.00%].
- **k and the comparator.** k (calls to M per fold, mean) is higher by 0.2 to 0.4 in the same 25
  rows: groups stop later, so a few more exploration calls are made. k-matched DimensionBest, matched
  at the noisy v2's k, therefore gets a different draw there; its acceptance moves in 9 rows (all
  all-eligible, verifier pairing, seeds 1, 3 and 4) by −3.92 to +3.27 points, and the gap against it
  by −3.27 to +3.70. The k = 0 and k = ∞ references are unchanged in every row. At the gate seed
  only one row's k changes (headline, kimi-k2.5, verifier), and the gate-seed gaps against k = 0 and
  k-matched DimensionBest equal the exact v2's (`S4_versions.md`) in all 48 rows.

**Evidence (summed over seeds, models, folds and groups):**

| Population | Pairing | Exact updates | Noisy updates | Uninformative (no update) | Groups stopped, noisy / exact |
|---|---|---|---|---|---|
| headline | gt_probes | 3,002 | 86 | 0 | 26 / 27 |
| headline | verifier | 32 | 1,336 | 0 | 7 / 16 |
| all-eligible | gt_probes | 11,560 | 150 | 0 | 1,158 / 1,160 |
| all-eligible | verifier | 0 | 4,850 | 1,641 | 992 / 1,220 |
| sensitivity | gt_probes | 6,000 | 159 | 0 | 289 / 289 |
| sensitivity | verifier | 0 | 2,739 | 420 | 270 / 276 |

- Exact updates in the `gt_probes` pairing are the ground-truth probes; its noisy updates are the
  exploration verdicts. The 32 exact updates in the headline verifier pairing are verdicts in fits
  where both fitted rates were 0 (counted as exact, spec change log).
- Uninformative verdicts come from groups with 1 − r − f ≤ 0: on all-eligible the BigCodeBench
  groups (false reject 0.64–0.98), on `sensitivity` HumanEval (f = 1.0 from 1 of 1 failure, κ_f = 0;
  spec change log, N6).

**Fitted rates** (`s5_v2_noise_rates.csv`, 8,768 group-fold rows):
- Headline: f = 0 in every fit (no signal-bearing false pass in any training fold; 2 of 400 fits
  have no signal-bearing failure at all); r per group: CRUXEval (no signal cell, pooled) 0 to 0.12,
  HumanEval completion 0 to 0.165, HumanEval-X Python 0 to 0.116; κ_f = ∞ in every fit, κ_r from
  13.5 to 3,527.
- All-eligible, seed 0: false reject 0.001–0.006 (lcb), 0.001–0.003 (humaneval), 0.64–0.98 (the
  BigCodeBench groups); false pass 0.003–0.63 by group; κ_f from 0.64 to 13.9, κ_r from 0.31 to 0.80.
- Sensitivity: κ_f = 0 in every fit (see N6).

**Reading (development figures).** On these populations the noise-aware update changes almost
nothing that is routed: v2's acceptance comes from v1's table (S4: v2 equals v1 without M in 44 of
48 gate-seed rows), and the update changes only how fast the posterior moves and when a group stops.
The update path is exercised (the evidence counts above), so the absence of a difference is a
measured one, not an unexercised path. **Qualification for the headline:** there f = 0 in every
fit, and a PASS with f = 0 has likelihood (1 − r) p ∝ p, which is the exact update. The headline's
1,336 noisy updates are therefore noisy in effect only when the verdict is a FAIL; the noise
handling of a PASS is exercised on all-eligible and `sensitivity` only (open point N6).

Status: built and run on the recommended rulings; pending the rulings on N1–N6. A ruling other than
the recommendation, N6 in particular, is run as its own logged version beside this one.
