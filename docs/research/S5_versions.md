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

## v2 with noisy verdicts, N6 rates (2026-11-27): `router_v2_noisy_n6_gt_probes`, `router_v2_noisy_n6_verifier`

`router_v2_noisy` with the N6 level (`RouterV2(..., noise="group_shrunk_n6")`; S5 spec §1.4, ruled
2026-11-26): Jeffreys pseudo-counts on the pooled and per-group rates, κ floored at 10 for both
rates, and every rate of a fit undefined when its training pool has no signal cell of one kind
(each PASS or FAIL in that fit then updates nothing and is counted as `rate_undefined`). Everything
else as `router_v2_noisy`: the same protocol, folds and probes (stream 21).

Source: `router/experiments/s5_v2_noise.py --n6` (at commit `5cb528a`, run at `6b9af70`); outputs
`out/s5_v2_noise_n6_{seeds,seed0,groups,rates}.csv` and `s5_v2_noise_n6.json`, byte-identical over
two runs (CSV files compared). The exact v2 rerun inside the script equals `out/s4_v2_seeds.csv` on
all 240 rows (checked by the script); `s4_v1`, `s4_v2` and the first `s5_v2_noise` reran
byte-identical after the code change.

**Against the exact-verdict v2, same rows (240).**
- **Acceptance:** equal in 238 of 240 rows. The other two, both Qwen3-Max held out, verifier
  pairing: all-eligible seed 3, 72.11 against 72.33 (as `router_v2_noisy`), and `sensitivity` seed
  1, 86.74 against 86.38 (+0.36 points, one task; `router_v2_noisy` equalled the exact v2 there).
- **Decisions:** differ on 37 tasks in 26 rows, all in the verifier pairing (24 all-eligible, 1
  headline, 1 `sensitivity`).
- **Cost:** −0.009 to +0.030 m$ per task; saving against the exact v2 −0.54% to +0.19%.
- **Gate seed:** gap 0.00 [0.00, 0.00] in all 48 rows; the saving's CI within [−0.03%, 0.00%].
- **Against `router_v2_noisy`:** acceptance differs in one row (the `sensitivity` row above).

**Evidence (summed over seeds, models, folds and groups):**

| Population | Pairing | Exact updates | Noisy updates | Uninformative | Rate undefined | Groups stopped, N6 / exact |
|---|---|---|---|---|---|---|
| headline | gt_probes | 3,000 | 87 | 0 | 1 | 26 / 27 |
| headline | verifier | 0 | 1,363 | 0 | 5 | 7 / 16 |
| all-eligible | gt_probes | 11,560 | 150 | 0 | 0 | 1,157 / 1,160 |
| all-eligible | verifier | 0 | 6,457 | 34 | 0 | 977 / 1,220 |
| sensitivity | gt_probes | 6,000 | 159 | 0 | 0 | 289 / 289 |
| sensitivity | verifier | 0 | 3,159 | 0 | 0 | 268 / 276 |

Against `router_v2_noisy`: on the headline no verdict is read as exact any more (32 before); on
all-eligible the uninformative verdicts fall from 1,641 to 34 (only `bcb_v014` keeps 1 − r − f ≤ 0,
in 14 group-fold fits); on `sensitivity` from 420 to 0.

**Fitted rates** (`s5_v2_noise_n6_rates.csv`):
- Headline: the pooled F is 0.033 to 0.25 (median 0.042); the rates are undefined in 2 of the 400
  fits (one (seed, model, fold) in both pairings: no signal-bearing failure in the training pool),
  which give the 6 `rate_undefined` verdicts. κ_f = ∞ in 99.5% of group-fold rows.
- `sensitivity`: HumanEval's f in its 140 group-fold rows with x_f = n_f = 1 is 0.148 to 0.203 (the
  change log's figure reproduces); κ_f and κ_r at the floor of 10 or infinite.
- Over the three populations, verifier pairing: f from 0.010 to 0.350, r from 0.003 to 0.815.

**Reading (development figures).** As with `router_v2_noisy`, the update changes almost nothing that
is routed; it changes how much evidence the posterior takes in (uninformative verdicts mostly gone)
and, on all-eligible, when groups stop. This is the v2 posterior E1 uses beside v3.

Status: the N6 version, ruled; the v2 posterior in E1 and v3's rate level.

## v3 (2026-11-27): `router_v3_gt_probes`, `router_v3_verifier`, variant `router_v3_pavg_*`

S5 spec §2, §12.1 (V1 (a) plug-in, V2 (a), N6 rates): v2's onboarding machinery (probes ≤ 5 per
group from stream 21, every tenth request explored, cap 100) with M's posterior from the hierarchical
ability model (`ability.NewModelPosterior`), M in each group's menu at its mean acceptance over the
group's training tasks; stopping on the offset SD ≤ 0.5, checked for every group after every update.

Source: `router/core/v3.py`, `router/experiments/s5_v3.py` (commits `6b9af70`, `f40970d`); outputs
`out/s5_v3_{seeds,seed0,groups,fits}.csv`, `s5_v3.json`, byte-identical over two runs (CSV files
compared). Protocol: `s4_v2.run` unchanged (every task scored, both pairings, three populations,
seeds 0–4, all 8 models held out), with `router_v2_noisy_n6` rerun on the same rows and probes.

**Against v2 (N6), same rows and probes, all seeds (240 rows):**

| Population | Pairing | Rows with the same decisions | Gap vs v2 (range) | Saving vs v2 (range) | Tasks decided differently |
|---|---|---|---|---|---|
| headline | gt_probes | 28 of 40 | −1.03 to +8.72 | −67.71% to +12.51% | 441 |
| headline | verifier | 29 of 40 | −6.15 to 0.00 | −0.96% to +13.92% | 319 |
| all-eligible | gt_probes | 0 of 40 | −1.74 to +1.53 | −16.49% to +9.34% | 2,024 |
| all-eligible | verifier | 0 of 40 | −2.40 to +1.09 | −3.10% to +9.26% | 1,261 |
| sensitivity | gt_probes | 10 of 40 | −1.79 to +8.60 | −60.69% to +12.30% | 969 |
| sensitivity | verifier | 14 of 40 | −3.23 to +2.51 | −2.00% to +8.33% | 529 |

(“Same decisions”: no scored task decided differently; the last column sums tasks over all rows.)

**Gate seed, rows whose paired CI excludes 0 on gap or saving** (`s5_v3_seeds.csv`): where v3 and v2
differ, v3 moves along the acceptance–cost trade-off rather than dominating. Examples: headline
Qwen3-Max (`gt_probes`) gap −1.03 [−2.59, 0.00], saving +5.79% [2.02, 10.43]; headline Opus
(`gt_probes`) gap +2.56 [−1.96, 7.00], saving −42.66% [−55.18, −30.74]; headline kimi-k2.5
(`verifier`) gap −4.10 [−7.54, −1.56]; all-eligible MiniMax, Sonnet, GLM (both pairings) gap 0.00,
saving −0.6% to −3.0% with CIs below 0.

**Stopping:** no group stops in any row (0 stopped, 0 out of budget; every group still exploring at
the end of the stream). The offset's prior SD √(σ_δ² + σ_γ²) is 0.96 to 1.80 (`s5_v3_fits.csv`), and
the evidence a stream gives (probes ≤ 5 per group plus every tenth request) does not bring it to
0.5. Realised k per fold (mean): headline 20.3 / 19.7, all-eligible 70.8 / 67.7, `sensitivity`
38.1 / 36.1 (`gt_probes` / `verifier`).

**Evidence:** exact updates 3,000 / 11,560 / 6,000 (headline / all-eligible / `sensitivity`,
`gt_probes`); noisy 1,363 / 6,566 / 3,160 (`verifier`); uninformative 34 (all-eligible `verifier`);
rate undefined 6 (headline).

**Fits:** σ_γ per fold 0.057–0.952 (headline; EM reaches its 50-round cap in most headline fits),
0.646–0.995 (all-eligible), 0.655–1.302 (`sensitivity`); σ_δ 0.44–1.56.

**`router_v3_pavg` (V1's logged variant):** against plug-in v3 its gap ranges from −0.65 to +1.53
(all-eligible), −0.51 to +6.15 (headline), −2.51 to +3.23 (`sensitivity`), with 2,396 tasks decided
differently over all rows (columns `pavg_*`).

**Checks:** k = 0 equivalence (cap 0 equals v1 without M), the S4.6 guard, exact probes, the
cache, the S2 garbage, true-label and one-sided shuffled-label tests (toy and real headline, both
pairings), all in `tests/router/test_core_v3.py`.

Status: built and run; kept or dropped by DP2 (E1), which is **no** (below).

## v4 (2026-11-27): `router_v4`, `router_v4_accept`

S5 spec §3, §12.2 (V3 (a), V4 (a), V5 (a)): v1's table plus, per group, the cheap-first ladder to the
group's best direct model with the rescue classifier (L = 2.0), entered as one more menu candidate
under v1's margin (m = 0.02). All eight models known; no budget cap.

Source: `router/core/v4.py`, `router/experiments/s5_v4.py` (commit `2267998`); outputs
`out/s5_v4_{seeds,seed0,fits}.csv`, `s5_v4.json`, byte-identical over two runs (CSV files
compared). Populations, folds and seeds as `s4_v1`.

**Gate seed, against v1 in the same mode (paired cluster-bootstrap 95% CIs):**

| Population | Policy | Acceptance | Cost (m$/task) | Gap vs v1 | Saving vs v1 | Tasks decided differently |
|---|---|---|---|---|---|---|
| headline | router_v4 | 84.62 | 5.28 | 0.00 [0.00, 0.00] | 0.00% [0.00, 0.00] | 0 |
| headline | router_v4_accept | 84.62 | 5.18 | 0.00 [0.00, 0.00] | 0.00% [0.00, 0.00] | 0 |
| all-eligible | router_v4 | 72.77 | 3.57 | 0.00 [0.00, 0.00] | 1.31% [0.38, 2.38] | 25 |
| all-eligible | router_v4_accept | 72.55 | 3.64 | 0.00 [0.00, 0.00] | 2.30% [0.30, 4.42] | 37 |
| sensitivity | router_v4 | 86.38 | 3.99 | 0.00 [0.00, 0.00] | 3.51% [0.47, 8.59] | 5 |
| sensitivity | router_v4_accept | 86.38 | 4.08 | +0.36 [0.00, 1.10] | 4.75% [2.63, 7.13] | 30 |

**Against C2's bar (`ruleA_escalate_pred`), gate seed:** headline gap +0.51 [0.00, 1.55], saving
−2.60% [−4.86, −0.83] (v4) and −0.60% [−3.53, 2.44] (v4 accept); all-eligible +0.44 [−0.68, 1.72],
−7.59% [−14.08, −2.64] (v4); `sensitivity` +1.08 [0.00, 2.42], −5.01% [−10.98, −0.89] (v4). v4 is
more expensive than C2's bar on every population at the gate seed (development figures; C2 is
scored in E2).

**All seeds, against v1 in the same mode:** gap −0.22 to 0.00 (v4) and 0.00 to +0.36 (v4 accept);
saving 0.00% (headline), 1.31% to 4.71% (all-eligible, v4), 3.39% to 3.53% (`sensitivity`, v4).

**What the ladder does** (`s5_v4_fits.csv`):
- Headline: the ladder is never chosen (0 of 3 groups in every fold), so v4 equals v1; t = 0.999999
  (escalate) and 0.999999 to 1.0 (accept).
- All-eligible: the ladder is chosen in 5.0 of 13 groups per fold on average (v4; lcb, cruxeval,
  mbpp, ds1000 among them), 1.9 in accept mode; t from 0.85 to 0.95.
- `sensitivity`: 2.2 of 6 groups (v4), t = 0.999999 (escalate).
- **The rescue classifier gave up on no scored task** in any population, seed or mode (0 give-ups).
  Scored tasks on a chosen ladder reach few decision points (1 to 4 per fold in the four
  gate-seed folds inspected on `sensitivity` and all-eligible), and at each the calibrated P was at
  or above t. On the headline and `sensitivity` (escalate) every training decision row has a later
  rung that passes, so the Platt map is the constant 0.999999 (`rescue.Platt` with one class) and t
  equals it: P < t never holds. On all-eligible t is 0.85 to 0.95 and the calibrated P at the scored
  decision points inspected was 0.96 to 0.99. The out-of-fold decisions on training rows give up
  at 170 (all-eligible, v4) to 203 (all-eligible, accept) points. The savings against v1 therefore
  come from the cheap-first order of the ladder, not from truncation.

**Checks:** S2 garbage, true-label and one-sided shuffled-label tests (`tests/router/test_core_v4.py`,
toy and real headline); one-sided shuffled-label check in the run (20 shuffles, gate seed) passes
for both modes on all three populations (headline: shuffled mean 46.6 [43.4, 49.7] against Random's
50.4).

Status: built and run with all models known; the onboarding layer (v4 on v2 or v3) depends on DP2
and is not built; the m and L traces are E2 (checkpoint 3).

## E1 arms (2026-11-27): v2 (N6) and v3 posteriors in arms A1, A2 (fixed k) and A3 (in-stream, per cap)

S5 spec §5, §12.3 (rulings E1 (a), E2 fixed, O1 (b) with A6, O2 restated). Versions run, each
against k-matched DimensionBest and A0 (v1 without M):
- `router_v2_noisy_n6_{labels}_fixedk` and `router_v3_{labels}_fixedk` in A1 (k random probes,
  stream 32) and A2 (k stratified probes, stream 33), k ∈ {10, 25, 50, 100}, the posterior fixed after
  the probes, the same probes for both posteriors and for the comparator (given the arm's probes and
  labels, `KMatchedGiven`);
- `router_v2_noisy_n6_{labels}_cap{k}` and `router_v3_{labels}_cap{k}` in A3 (in-stream, S0.13's
  limits, stream 21), labelled by the cap, at the realised k per fold, each matched by k-matched
  DimensionBest at its own realised k with A5's label mix.

Scored stream: one task per problem per seed (stream 34; headline 180, `sensitivity` 244,
all-eligible 355 scored tasks per seed). Every k of the grid is reached in every population (every
fold has at least 100 training tasks where M is available).

Source: `router/experiments/s5_e1.py` (commit `f40970d`); outputs `out/s5_e1_<population>.csv`
(960 rows each), `s5_e1_<population>_a3_groups.csv`, `s5_e1_<population>.json`. A smoke run of
seed 0, `gt_probes`, k ∈ {10, 100} on the headline was made before the evaluator commit to time the
script; its A1 rows were not read (only five A2/A3 lines of one model were printed).

**Gate seed, `gt_probes`, the number of held-out models (of 8) meeting each condition at each k**
(condition (i): v3 against k-matched DimensionBest, saving > 0 and gap ≥ −2; condition (ii): v3
against v2, gap ≥ 0 and saving ≥ 0, one strictly, decisions not identical):

| Population | Arm | k = 10 (i / ii / both) | k = 25 | k = 50 | k = 100 |
|---|---|---|---|---|---|
| headline | A1 | 6 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 |
| headline | A2 | 4 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 | 8 / 0 / 0 |
| sensitivity | A1 | 6 / 0 / 0 | 7 / 0 / 0 | 8 / 1 / 1 | 8 / 3 / 3 |
| sensitivity | A2 | 3 / 2 / 0 | 3 / 0 / 0 | 7 / 1 / 1 | 6 / 2 / 1 |
| all-eligible | A1 | 4 / 2 / 0 | 6 / 4 / 2 | 6 / 5 / 3 | 7 / 3 / 3 |
| all-eligible | A2 | 2 / 3 / 1 | 3 / 3 / 1 | 3 / 2 / 0 | 3 / 3 / 0 |

v2 (N6) against the same comparator meets condition (i) in 5, 7, 7 and 8 of 8 headline A1 models
at k = 10, 25, 50, 100. On the headline A1 rows at the gate seed, v3 and v2 make identical decisions for 4 (k = 10)
or 6 (k = 25, 50, 100) of the 8 held-out models (`s5_dp2_models.csv`).

**The `verifier` pairing:** k-matched DimensionBest given verifier labels falls to 54–67%
acceptance on the headline (A1, A2) against 81–83% for v2 and v3: CRUXEval's UNKNOWN verdicts are
dropped, so the comparator rates M in the `code_completion` dimension from its HumanEval-completion
labels alone and routes CRUXEval tasks to it. Gaps against it there are 13 to 36 points.

**A3:** realised k per fold (mean over models) at caps 10 / 25 / 50 / 100: headline v2 10.0 / 17.6 /
17.6 / 17.6 and v3 10–16 / 17.6–34.0 (the caps 25, 50 and 100 give the same run on the headline,
whose stream ends first); `sensitivity` v2 10–10.2 / 25–25.2 / 32.4–37.4 / 32.4–37.4; all-eligible v2
10 / 25 / 50–52 / 60.6–67.0. Under v3 no group stops in any A3 run (every group ends exploring or out
of budget; `s5_e1_*_a3_groups.csv`); under v2, 131 (headline), 2,205 (`sensitivity`) and 8,240
(all-eligible) group-fold ends are stops.

## DP2 (2026-11-27): **no**

By the ruled rule (S5 spec §6, CLAIMS §3 with A7), computed by `router/experiments/s5_dp2.py`
(committed with its toy test in `f40970d`, before the first E1 run) from `out/s5_e1_headline.csv`;
outputs `out/s5_dp2.json`, `out/s5_dp2_models.csv`.

Headline, `gt_probes`, arm A1, the v3 posterior, gate seed 0:

| k | Reached | Meet (i) | Meet (ii) | Count (both) | Holds (≥ 5 of 8) |
|---|---|---|---|---|---|
| 10 | yes | 6 | 0 | 0 | no |
| 25 | yes | 8 | 0 | 0 | no |
| 50 | yes | 8 | 0 | 0 | no |
| 100 | yes | 8 | 0 | 0 | no |

**Verdict: no** (it holds at none of the four reached k). The separate reading (5 of 8 on each
condition, possibly different models; not the rule) also gives no, since condition (ii) is met by no
model at any k. Condition (i) alone would hold at every k, as A7 anticipated for a cost-aware router
against the full DimensionBest.

Why condition (ii) fails, per model (`s5_dp2_models.csv`): v3 and v2 decide every scored task
identically for 4 of the 8 held-out models at k = 10 and 6 of 8 at k = 25, 50 and 100 (counted as not beating, A7); where
they differ, v3 loses acceptance or cost: Qwen3-Max gap −0.56 with saving +3.2 to +3.5% at every k;
Opus gap +0.56 to +1.67 with saving −0.30% to −7.14% at k = 25 to 100, and +2.22 with −129.94% at
k = 10; gpt-5.4 at k = 10 gap 0.00, saving −0.88%; kimi-k2.5 at k = 10 gap −1.67. On seeds 1–4,
condition (ii) is met by at most 2 of the 8 models at any k, and both conditions jointly by at most
2 (seed 1, k = 50). No "at the threshold" label applies,
since no model meets both conditions.

**Consequence (CLAIMS §3, DP2's "no" branch):** the routing model is the shrunk lookup table (v2);
the hierarchical model is reported as an ablation. Its probability-model comparison is S5.1 below.

## S5.1 (2026-11-27): the ability model as a probability model

Not a router version; logged here as the S5.1 measurement. Source `router/experiments/s5_s51.py`
(commit `ebc50d1`); outputs `out/s5_s51_{scores,ci,rank,fits,sim}.csv`, `s5_s51.json`, byte-identical
over two runs (every file compared).

**Mean held-out log-likelihood per task (nats), gate seed, median over the 8 held-out models,
`gt_probes`, posterior predictive** (higher is better):

| Population | Model | k = 0 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| headline | hierarchical | −0.544 | −0.493 | −0.501 | −0.491 | −0.484 |
| headline | lookup Beta | −0.541 | −0.520 | −0.501 | −0.489 | −0.483 |
| headline | 1PL | −0.604 | −0.539 | −0.547 | −0.532 | −0.525 |
| headline | base rate | −0.541 | −0.541 | −0.541 | −0.541 | −0.541 |
| sensitivity | hierarchical | −0.535 | −0.492 | −0.481 | −0.466 | −0.461 |
| sensitivity | lookup Beta | −0.546 | −0.483 | −0.480 | −0.467 | −0.462 |
| all-eligible | hierarchical | −0.528 | −0.517 | −0.497 | −0.489 | −0.478 |
| all-eligible | lookup Beta | −0.530 | −0.510 | −0.506 | −0.492 | −0.479 |

- **Hierarchical against the lookup Beta (paired CIs, gate seed, `gt_probes`):** the median
  difference is −0.007 to +0.012 nats at every k ≥ 10 on every population; per model, the CI lies
  above 0 for 0 to 3 of the 8 and below 0 for 0 to 2 of the 8 at k ≥ 10.
- **Hierarchical against the 1PL:** +0.026 to +0.063 nats (median); CI above 0 for 3 to 5 of 8.
- **With verifier labels** the hierarchical model's log-likelihood does not improve with k on the
  headline (−0.544 at k = 0, −0.566 at k = 100) and improves slightly on `sensitivity` and
  all-eligible; the lookup Beta stays near its prior.
- **Rankings per draw** (Spearman of the eight δ from k probes against a fit on all eight, 25 draws
  per population and k): headline median 0.857 at k = 10 (min 0.405) to 0.976 at k = 100 (min
  0.905); all-eligible 0.595 (min 0.167) to 0.929; `sensitivity` 0.619 (min 0.333) to 0.976.
- **σ_γ (S2 (a)):** fitted per fold 0.057–0.952 on the headline, where EM reaches its 50-round cap in
  93% of fits, 0.646–0.995 (all-eligible) and 0.655–1.302 (`sensitivity`). Simulated at the gate
  seed's fold-0 fit (20 data sets): the refitted σ_γ is 0.09 (headline), 0.70 (all-eligible) and 0.65
  (`sensitivity`) times the true value (medians); the 90% Laplace interval of the offset covers the
  true offset in 58%, 68% and 69% of cases (medians over the data sets; ranges 38–79%, 59–82%,
  50–77%). The offset SD the stopping rule reads is too small on all three populations at these
  values (coverage includes the plug-in μ_g's error, as the router does).
- No predicted probability was clipped.

## v4 forced ladder (2026-11-28): `router_v4_ladder`, `router_v4_ladder_accept` (L trace)

S5 spec §13.1 (ruling 3 of the checkpoint 2 review). The fit is `router_v4`'s, but every group whose
ladder has two or more rungs takes its ladder with rescue truncation. Single-rung groups and the pool
row keep v4's choice. Logged at m = 0.02 over L ∈ {0.5, 1.0, 2.0, 4.0}, so 8 versions.

- **Source:** `router/core/v4.py` (`force_ladder`), commit `cc3c3a3`.
- **Run:** in E2 (below), headline only.

**Gate seed (headline):**

| Policy | Acceptance | Cost (m$/task) | Give-ups | Tasks decided differently from v1 |
|---|---|---|---|---|
| router_v4_ladder | 85.13 | 5.75 | 0 | 35 |
| router_v4_ladder_accept | 36.92 | 0.21 | 2 | 182 |

- **The L trace is flat:** every L gives the same rows in every seed of the main run, in the
  verifier sweeps and in the CRUXEval ≥ 0.8 run.
  - The exceptions are two price runs, accept mode only (`price_Qwen3-Max_x2` and
    `price_kimi-k2.5_x0.5`). There L = 0.5 and 1.0 give up on 0 tasks, L = 2.0 on 2 and L = 4.0 on 14.
  - Acceptance there is 36.92, 36.92, 35.90 and 29.74 at L = 0.5, 1.0, 2.0 and 4.0.
- **Tasks decided differently from v1, seeds 1–4:** 29–35 (escalate) and 182–188 (accept).
- **Shuffled-label check** (one-sided, 20 shuffles, gate seed): passes in both modes.
  - Escalate: 46.56 [43.40, 49.73].
  - Accept: 49.21 [45.23, 53.18].
  - Random's expected acceptance is 50.38.
- **Against the references (§13.2)**, i.e. perfect truncation by the classifier's own label, and
  untruncated:
  - **Escalate:**
    - In every seed (0–4), no scored task reaches a decision point where no later rung succeeds.
      So perfect truncation equals untruncated, and the classifier gives up on 0 tasks.
    - The share of the perfect-truncation saving that is realised is undefined (the denominator is
      0). On the headline development split, seeds 0–4, the perfect-truncation bound gave up on
      nothing.
  - **Accept:**
    - The classifier gives up on 2 tasks in every seed. Perfect truncation gives up on none, so
      both give-ups had a later rung that succeeds.
    - Against perfect truncation, which here equals untruncated: gap −1.03 [−3.11, 0.00], saving
      48.6% [0.0, 74.1] (gate seed).

Status: logged; reported beside `router_v4` in E2. C2's comparison stays on `router_v4`.

## E2 (2026-11-28): cost at matched acceptance (S5.3), headline development split

**Spec and source:**
- S5 spec §7 and §13.3. Rulings E3 (ACRouter on its 67 tasks) and E4 (a) (the cheapest traced point
  with acceptance ≥ the comparator's).
- Source: `router/experiments/s5_e2.py` (commits `cc3c3a3`, `94a49f7`).
- Outputs: `out/s5_e2_{main,lenient,price,verifier}_*.csv` and `s5_e2_main.json`, byte-identical
  over two runs (every file compared).

**Policies run** (headline, 195 tasks, seeds 0–4):
- **Traced, each point its own logged version:**
  - v1 and v1 accept over m ∈ {0, 0.01, 0.02, 0.05, 0.10};
  - v4 and v4 accept on the m trace at L = 2.0 and the L trace at m = 0.02 (8 points each);
  - v4 ladder in both modes on the L trace.
- **Not traced:** the §13.2 references, and every R2 baseline, LinUCB and kNN included.

**Checks:**
- `router_v1`, `router_v1_accept` and the S4 baselines reproduce `s4_v1`'s headline acceptance and
  cost in every seed exactly. `router_v4` and `router_v4_accept` reproduce `s5_v4`'s.
- `s4_v1` reran byte-identically after `run_dev` gained `verifier_scale`.

**v4 decides every task exactly as v1 does.** At every traced point, in every seed and every run (main,
16 price runs, verifier ×10 and ×100, CRUXEval ≥ 0.8), `router_v4` and `router_v4_accept` make the
same decision as v1 in the same mode at the same m on every task: 0 tasks differ. The ladder is never
chosen on the headline. So every v4 row below is v1's table, and the rescue classifier acts only in
the forced-ladder version.

**Gate seed, traced points (acceptance, cost in m$/task):**
- **v1 = v4, escalate:**
  - m = 0 and 0.01: 85.13, 5.35.
  - m = 0.02 and 0.05: 84.62, 5.28.
  - m = 0.10: 84.10, 4.95.
  - The L trace is flat.
- **v1 accept = v4 accept:**
  - m = 0: 85.13, 5.94.
  - m = 0.01: 84.62, 5.91.
  - m = 0.02: 84.62, 5.18.
  - m = 0.05: 84.62, 5.28.
  - m = 0.10: 84.10, 4.95.
- **Baselines:**
  - best single: 85.13, 5.94.
  - `cellbest_pred`: 84.62, 5.18.
  - `ruleA_escalate_pred` (C2's bar): 84.10, 5.15.
  - `dimension_best_cost_aware`: 84.62, 5.71.
  - `fixed_cascade_escalate`: 85.13, 5.51.
  - `zero_loss_pred`: 84.62, 5.18.
  - `zero_loss_true`: 84.10, 5.17.
  - LinUCB: 85.64, 5.37.
  - kNN: 83.08, 4.54.
  - Random: 47.69, 2.87.

**Cost at matched acceptance, gate seed.** Each row gives the matched point, its gap in points and its
saving in % against the comparator, with the paired 95% CI. The CI is conditional on the selected
point.

| Comparator (acceptance) | v4 (= v1) | v4 ladder |
|---|---|---|
| best single (85.13) | `router_v4_m0`: 0.00, 10.03% [4.81, 15.53] | 0.00, 3.18% [0.86, 6.02] |
| `cellbest_pred` (84.62) | `router_v4`: 0.00, −1.99% [−7.13, 1.98] | +0.51, −11.08% [−18.45, −4.74] |
| **`ruleA_escalate_pred` (84.10), C2's bar** | **`router_v4_m0.1`: 0.00 [−1.52, 1.52], 3.88% [1.16, 7.27]** | +1.03, −11.75% [−18.83, −6.27] |
| `dimension_best_cost_aware` (84.62) | `router_v4`: 0.00, 7.51% [3.22, 12.38] | +0.51, −0.74% [−3.00, 1.77] |
| `fixed_cascade_escalate` (85.13) | `router_v4_m0`: 0.00, 2.91% [2.64, 3.20] | 0.00, −4.48% [−10.13, −0.15] |
| `zero_loss_pred` (84.62) | `router_v4`: 0.00, −1.99% [−7.13, 1.98] | +0.51, −11.08% [−18.45, −4.74] |
| `zero_loss_true` (84.10) | `router_v4_m0.1`: 0.00, 4.24% [2.30, 6.52] | +1.03, −11.33% [−18.81, −5.07] |

- **v4 ladder accept** (36.92) is "not matched" against every comparator.
- **v4 accept** matches with the same points as v1 accept. Against C2's bar it gives `m0.1`, 3.88%
  [1.16, 7.27]; against the fixed cascade, −7.91% [−14.89, −2.01].

**C2's row** (family v4 against `ruleA_escalate_pred`). These are labels, not a verdict; C2 is scored
in S7.1.
- **Gate seed:** "saving > 0 on the point estimate" is yes and "saving CI above 0" is yes.
- **Seeds 1–4:** the matched point is `router_v4_m0.1` in every seed, with saving +2.19% to +3.88%
  and gap 0.00 to +1.54.
- **Context:** the saving is v1's table, identical to v1's own row. The rescue classifier contributes
  nothing to it on the headline.

**Sweeps (gate seed, matching redone in every run):**
- **Price, ×0.5 and ×2 per model (16 runs):** every minimum and maximum is in
  `out/s5_e2_price_ranges_{points,matched}.csv` (`s5_e2 ranges`).
- **Price runs, key rows:**
  - v4 (= v1) against C2's bar: matched in 16 of 16, saving > 0 in 9 of 16, saving −4.61% to
    +3.89%, gap 0.00 to +0.51.
  - Against best single: 9.20% to 10.44% in 16 of 16.
  - Against `fixed_cascade_escalate`: 1.48% to 5.60% in 16 of 16.
  - Against `dimension_best_cost_aware`: 6.51% to 14.64% in 16 of 16.
  - v4 ladder against C2's bar: saving −13.50% to −3.82% (0 of 16 > 0), gap +0.51 to +1.03.
- **Verifier cost ×10 and ×100:**
  - v4 against C2's bar: `m0.1`, 4.01% and 5.29% at gap 0.
  - v4 ladder: −13.94% and −11.80%.

**CRUXEval ≥ 0.8 (gate seed; fitted under S0.1, scored leniently):**
- Every acceptance rises; best single reaches 99.49.
- Every matched saving above is unchanged. For example, v4 against C2's bar is `m0.1`, 3.88% [1.16,
  7.27].

**Released ACRouter, on its 67 covered tasks** (a subset, never in the 195-task tables):
- ACRouter: 89.55 acceptance, 5.86 m$/task.
- At the default point, v1 and v4 have the same acceptance, with saving 15.57% [6.10, 26.89] (seeds
  1–4: 14.23% to 15.56%).
- Matched on the subset:
  - v4 (`m0.1`): 18.95% [9.06, 30.29];
  - v4 ladder: 5.08% [0.72, 11.14].
- C2's bar on the subset: 17.05% [7.80, 27.88].

**S2 metrics (gate seed):** CPAT at the floor (best single, 85.13) is not defined for v1, v4 and C2's
bar, which are below the floor. It is 6.76 m$ for v4 ladder and 6.98 for best single.

## E3 (2026-11-28): simulated verifier noise (S5.4), headline development split

**Spec and source:**
- S5 spec §8 and §13.4; ruling E5 (a).
- Source: `router/experiments/s5_e3.py` (commit `cc3c3a3`), with `NoiseVerifier` on stream 35.
- Outputs: `out/s5_e3_{real_mask,no_mask,real_verifier}.csv`, byte-identical over two runs.
- A sensitivity analysis only (R1).
- Policies: v1 and v4 in both modes, C2's bar, both fixed cascades and best single. They are fitted
  and scored under the simulated verifier, over seeds 0–4.

**Real no-signal mask (main):**
- **Cells judged:** the verifier judges only the 240 signal cells of 1,560, which hold 14 true
  failures and 226 true successes. The realised false-pass rate is therefore coarse: 0.143, 0.286 and
  0.357 at ε = 0.1, 0.2 and 0.3 (uniform, gate seed).
- **v4's acceptance** equals its real-verifier acceptance in every (type, ε, seed): gap 0.00 in all 65
  rows. Its cost against the real verifier moves by +1.09% to −0.76% (gate seed). It gives up on 0
  tasks.
- **Across all policies**, the gap against the real verifier lies between −2.05 and +2.05 points.
- **v4 against C2's bar under the same noise:** gap 0.00 to +2.05, saving −6.38% to −1.76% (all
  seeds). v4 equals v1 in 59 of 65 (type, ε, seed) rows.
- **ε = 0 differs from the real-verifier row.** The S0.1 truth replaces the real verdicts on signal
  cells, so v1 and v4 are 1.09% cheaper there at the same acceptance (gate seed).

**No mask (variant (b)), where every cell gives a simulated verdict:**
- **v4 departs from v1:** it equals v1 in only 4 of 65 rows, and gives up on 0 to 39 tasks summed over
  seeds per configuration.
- **v4 against the real verifier:** gap −4.62 to +8.21.
- **v4 against C2's bar under the same noise:** gap −3.08 to +8.72, saving −38.52% to +31.64%.
- **Across all policies**, the gap against the real verifier is −12.31 to +9.74.
- **At ε = 0** (truth on every cell), v1 gains +3.59 points over the real verifier (gate seed).
