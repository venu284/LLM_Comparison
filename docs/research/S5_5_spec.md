# S5.5 spec: improve, re-test and freeze the candidate list (pre-registration)

_Written 2026-11-29 on branch `s5-improve` (from `main` at `3db8459`), before any S5.5 code or
run. Status: **ruled at the checkpoint 1 review (2026-11-29)**; §9 holds the checkpoint 2 pins. Each section is
committed before the code or run it governs. A change after a ruling needs a dated entry in the
change log (last section) giving the reason._

Sources read: plan §1 (C1, C2, the decision points), §2 (build order, "kept only if", the deferred
parts), §4 S4, S5 and S7, §6 (R1–R16); CLAIMS S0.1–S0.3, S0.5–S0.8, S0.11, S0.13, §3–§6, O1–O19,
A1–A9; `docs/research/S5_spec.md` (all rulings, §12, §13, change log) and `S5_versions.md`;
`router/sim/stats.py` (`dev_folds`, `cross_fit`, `STREAM_IDS`), `router/data/splits.py`,
`router/core/{policy,v4,lookup}.py`, `router/baselines/run.py`, `router/experiments/s4_v1.py`,
`s5_e1.py`, `s5_e2.py`, `s5_v4.py`.

Open points list their options and a recommendation (**rec.**). Rules already in force are marked
**(fixed)** with their source.

---

## 0. What this spec decides, and on what evidence

**The keep rules here are not blind (fixed: brief; S0.7).** The development figures they compare
already exist: they were computed in S5 and are in `S5_versions.md` and `router/experiments/out/`.
Every option below is stated with what those figures already say under it. S0.7 allows open-ended
iteration on the development split. Presenting a keep rule as pre-registered is not allowed, and
this spec does not do so. Only the per-fold selection rule (§4) and S7's settings (§5) are
pre-registered, and they are pre-registered with respect to the **evaluation population**, which
nothing in S5.5 touches (R14).

**What can change list (a).** The S0.3 performance gate has no new model: all eight models are
known (S0.3, S0.11). With no new model, v2 and v3 reduce to v1 (S5 spec §3, V3 (a): no probes, no
exploration, the same table; E2 did not run them separately). The candidate list that per-fold
selection chooses from (list (a), §3.1) can therefore only contain v1's and v4's families, in either
mode, over their hyperparameter grids, plus any S5.5 candidate the user rules in. The v2 and v3 keep
rules (§1) do not change list (a). They change list (b) (§3.2) and which onboarding layer S7's E1
and the live held-out demonstration (S0.9) use.

**Two different selections (fixed: S0.6, A9; S5 spec §13.3).** They are kept apart throughout.
- **The per-fold selection rule** (S0.6, O7; §4). For each outer fold it picks one configuration
  from list (a), using only the 4 inner folds. The selected configuration is refitted and scores the
  outer fold once. It feeds the S0.3 performance gate.
- **E2's matching** (E4 (a); A9). It takes the cheapest point of a traced family whose acceptance is
  at least the comparator's, computed after scoring and over the scored tasks, with a CI that is
  conditional on the selection. It feeds C2's comparison (v4's matched saving against v1's, both
  against Rule A escalated). It is not a selection rule and is never used as one.

**Development figures only (fixed: S0.6, S0.7, R14).** Every figure in this spec is a development
figure on `splits.DEV`, not a result. No router, baseline or selection rule is fitted, selected or
scored on `splits.EVAL` in S5.5. The S7 pipeline's dry run (checkpoint 2) uses development folds in
place of the outer folds.

**Where the figures come from.** The keep-rule, grid, coverage and S5.6 figures in §1, §2.1, §3
and §6 are recomputed from committed outputs by one read-only script,
`router/experiments/s5_5_cp1.py` (§6.4), which writes `out/s5_5_cp1_*.csv`. Every other figure
names its source inline: `S5_versions.md` and the output file behind it, `CLAIMS.md` or an
`out/` file of an earlier stage.

---

## 1. Keep rules (plan §2 build order)

Plan §2: "Each part is kept only if it beats the version before it on the development split (S0.6,
S0.7)". v1 is "always built; the floor", v2 "always built", v3 "kept only if DP2 says yes", v4 "kept
only if it beats the fixed cascade". S4.2's note defers v2's keep decision to S5.5.

All figures are gate-seed development figures on the populations named, from
`out/s5_5_cp1_keep_{v2,v4,matched}.csv`, unless stated. A7's shape is "gap ≥ 0 and saving ≥ 0, at
least one strictly". S0.3(c)'s shape is "saving > 0 and gap ≥ −2". Both use the 10⁻⁹ tolerance of S5
spec §6.

### 1.1 v2: bounded onboarding (open point K2)

**What the rule changes.** Not list (a) (§0). If v2 is kept, v2 with the N6 rates
(`router_v2_noisy_n6`) is the onboarding layer in S7: E1's arm A3 and the live held-out
demonstration (S0.9). If v2 is not kept, the router as frozen ignores a new model (A0, v1 without
it). E1 still reports v2's arms as logged versions either way, since C1 is the onboarding curve
measured across the arms, not a property of the frozen router.

**Not a test.** "v2 without the new model against v1" is equal by construction (the k = 0
equivalence, R11, tested in S4 and S5). It cannot decide anything.

**Options, with what the S5 outputs already say:**
- **(a) Against A0, the version before for a new model**, per held-out model, A7's shape, at least 5
  of 8, on the headline, `gt_probes`, arm A3 (the router's own onboarding rule, S0.13 limits). **0 of
  8 at every cap** (10, 25, 50, 100). Over every E1 row (3 populations × 5 seeds × 2 pairings × 3
  arms × 4 k × 8 models = 2,880), A7's shape holds once: `sensitivity`, seed 2, `gt_probes`, A2,
  k = 25, Qwen3-Max, gap 0.00, saving +0.017%. **Not kept.**
- (b) Against A0 in S0.3(c)'s shape. It holds in 3 of the 2,880 rows: the row above, and
  all-eligible seed 1, A1, k = 10, Qwen3-Max, in both pairings (gap −1.13, saving +0.43% and
  +0.42%). **Not kept.**
- (c) Against k-matched DimensionBest (C1's comparator) in S0.3(c)'s shape: headline, `gt_probes`,
  A1, 5, 7, 7 and 8 of 8 at k = 10, 25, 50 and 100; A3, 4, 5, 5 and 5 of 8 at caps 10 to 100.
  **Kept** at the threshold of 5 for most k. A7's own reason applies: this comparator ignores cost,
  so a cost-aware router meets it without routing to the new model.
- **(d) The plan's "always built" governs: v2 is kept as the onboarding layer whatever its
  development figures, and (a)'s figures are reported as the measured answer (rec.).** Goal 2 needs
  an onboarding layer, and DP2's "no" branch names the shrunk lookup table as the routing model.
  C1's verdict comes from E1 in S7 either way. Under (a) the frozen router would not onboard at all,
  so the live held-out demonstration would show A0 only.

**Why v2 does not beat A0 here (measured).** The probe and exploration cost is spread over the
scored tasks (180 per seed on the headline). At the gate seed on the headline, v2's saving against
A0 is −0.99% to −2,855.66% across arms and k (`gt_probes`). Its acceptance equals A0's for 6 to 8
of the 8 held-out models at each arm and k. Its acceptance gains are with Opus held out: +12.78 to
+13.89 points in A1 at k ≥ 25 and in A2 at k = 100, with savings of −1,054% to −2,856%. S4 measured the break-even stream at 306 to 283,796 tasks,
never reached in 4 of 240 rows.

### 1.2 v3: the hierarchical model (fixed: DP2 no)

Not kept, and out of list (a) (DP2, CLAIMS §3 with A7). S7 runs it as the ablation: E1's arms A1, A2
and A3 with the v3 posterior beside v2, as in S5 (§3.2). Any σ_γ change is a logged v3 version and
does not re-decide DP2 (§2.5).

### 1.3 v4: the stop-or-escalate classifier (open point K4)

**What the rule changes.** If v4 is kept, its family (both modes; the points of §3.1) enters list
(a). If not, list (a) holds v1's family and any kept S5.5 candidate. Either way S7 runs v4's traces
in list (b) for C2 (A9 compares v4's matched saving with v1's).

**Options, with what the S5 outputs already say** (E2's matching, E4 (a), on the headline):
- (a) **The plan's text:** v4's matched saving against `fixed_cascade_escalate` > 0. Gate seed:
  `router_v4_m0`, gap 0.00, saving 2.91% [2.64, 3.20]; seeds 1–4, 2.24% to 2.91%. **Kept**, but v1's
  family gives the identical row (`router_v1_m0`, 2.91%), so the rule keeps a classifier that changes
  no decision.
- **(b) A9-consistent: (a), and v4's matched saving against the fixed cascade strictly above v1's
  under the same matching (rec.).** Equal in every seed (2.91% = 2.91% at the gate seed; 0 tasks
  decided differently in every E2 run). **Not kept.** This is the same test A9 applies to C2,
  against the plan's comparator instead of C2's bar.
- (c) v4 against v1 in the same mode at the default point (m = 0.02, L = 2.0), A7's shape, by
  population (`out/s5_v4_seeds.csv`):
  - headline: 0 tasks differ in either mode and any seed. **Not kept.**
  - all-eligible: `router_v4` saving 1.31% [0.38, 2.38] at gap 0.00; A7's shape holds in 4 of 5 seeds
    (seed 2: gap −0.22). `router_v4_accept`, 5 of 5. **Kept.**
  - `sensitivity`: 3.51% [0.47, 8.59] at gap 0.00 (`router_v4`); 5 of 5 seeds in both modes.
    **Kept.**

  The population decides the outcome. S0.11 makes the headline the population for cascade claims.
  S5 measured that the savings on all-eligible and `sensitivity` come from the cheap-first order of
  the ladder, not from truncation (0 give-ups on scored tasks).
- (d) The plan's text at the default point, A7's shape: headline gap −0.51, saving 4.08% [2.79,
  6.23] against `fixed_cascade_escalate`. A7's shape fails (gap < 0), but S0.3(c)'s shape holds.

**Rec. (b) on the headline.** v4 is not kept for list (a) and runs in list (b). Proposed plan text
(for the Outcome): "router v4 … kept only if its matched saving against the fixed cascade is
strictly above router v1's under the same matching, on the headline development split (as A9)".

### 1.4 The keep rule for S5.5 candidates (open point K5)

It applies to each new version the user rules in (§2) and decides whether it enters list (a). Points
added to an existing grid (I1) are hyperparameter points of v1's and v4's families. They join the
families' grids and need no keep test.
- (a) A7's shape against the version it extends (v1 or v4, same mode) at its default point, on the
  headline, gate seed.
- **(b) Its family's matched saving against `cellbest_pred` (S0.3(c)'s comparator) strictly above
  v1's family's in the same mode, under E4 (a)'s matching, on the headline, gate seed, with seeds 1–4
  beside (rec.).** It ties the keep rule to the gate's comparator, as A9 ties C2 to Rule A escalated.
  Matching over the trace avoids judging at a single m. Measured reference: v1's family against
  `cellbest_pred` matches at `router_v1` (m = 0.02), saving −1.99% [−7.13, 1.98] at gap 0.00 (seeds
  1–4: −2.39%, +0.31%, −2.23%, −2.06%). In accept mode it matches at `router_v1_accept`, 0.00%
  (v1 accept at m = 0.02 equals CellBest-pred in every seed).
- (c) No filter: every candidate the user rules in enters list (a), and nested selection decides on
  the inner folds. More fits (§3.1); the development split's 195 headline tasks then judge nothing.

---

## 2. Improvement candidates (open points I1–I7)

Each item states its reason from a measured S5 figure, its logged-version name and what would be
built. Nothing is built before the user rules. Every built version gets all S2 metrics, five seeds,
paired CIs, the S2 garbage tests and the one-sided shuffled-label check (brief), and is logged in
`docs/research/S5_5_versions.md`, discarded ones included.

### 2.1 I1: the margin grid

**Reason (measured).** In every seed the matched point of v1's and v4's families against Rule A
escalated is `m = 0.10`, the top of the traced grid {0, 0.01, 0.02, 0.05, 0.10}
(`s5_5_cp1_keep_matched.csv`). On the scored development folds `m = 0.10` is also the cheapest v1
point. Its gaps are −1.03 against `best_single` and −0.51 against `cellbest_pred` in every seed
(`s5_5_cp1_grid.csv`), so the grid ends before S0.3's −2 acceptance bound is reached. No traced
point reaches S0.3(a)'s 20% saving against the best single model on point estimates. The highest is
16.72% (m = 0.10, seeds 0–3; 16.10% at seed 4).

**Options:**
- **(a) Extend m by {0.15, 0.20, 0.30} for v1 and v4 alike, both modes (rec.).** m is a per-group
  margin on shrunk acceptance. S0.3's −2 applies to overall acceptance, which the read-out puts at
  −1.03 at m = 0.10. v1's and v4's traces get the same points, so A9's comparison is unaffected.
  Names follow S5: `router_v1_m0.15`, `router_v4_m0.2`, `router_v1_accept_m0.3`, and so on.
- (b) (a) plus interior points {0.03, 0.07}.
- (c) No extension.

No random draw, so no stream id.

### 2.2 I2: price robustness of the matched saving

**Reason (measured).** Against C2's bar the v4 family (= v1's) matches in 16 of 16 price runs. Its
saving is above 0 in 9 of 16, ranging from −4.61% to +3.89% (`S5_versions.md`, E2 sweeps;
`out/s5_e2_price_ranges_matched.csv`). Both v1's table and Rule A escalated depend on prices.

**Options:**
- **(a) No candidate; the sweep is reported as measured (rec.).** A change tuned on the price sweep
  would be fitted to the development figure the sweep reports. C2's A9 test compares v4 with v1, and
  a change to v1's table moves both by the same amount.
- (b) A cost-relative margin for Rule A: take a cheaper column only when it is cheaper by at least x%
  as well as within m (`router_v1_mc{x}`). Specified further only if ruled in.

### 2.3 I3: accept on UNKNOWN (V5), outside C2

**Reason (measured).** S3.2: the oracle-on-no-signal bound's saving over Rule A escalated (+52.5
points) comes from accepting a cheaper rung's correct output on no-signal cells. 88.9% of the
headline's complete-case tasks give no verifier signal (`artefacts.yaml`). v4 can only escalate or
give up on UNKNOWN (S5 spec V5); accept mode accepts every UNKNOWN.

**What would be built (`router_v4_uacc`, escalate base):** per group, a calibrated classifier
P(the current rung's output succeeds under S0.1 | its verdict is UNKNOWN, the predicted group, the
model, the `content_text` embedding, the rungs tried so far). Platt calibration on out-of-fold
predictions, with inner folds as the rescue classifier's (`difficulty.grouped_folds` over problems).
Accept when P ≥ t_acc. t_acc is the smallest threshold whose out-of-fold acceptance loss, against
the same ladder escalating on every UNKNOWN, is ≤ L = 2.0 points (P11's L, unchanged). The ladder's
stop frequency q_j becomes P(PASS) plus the out-of-fold accepted share of UNKNOWN. The ladder enters
the menu under v1's margin as v4's does (§12.2 of the S5 spec), with a forced variant
`router_v4_uacc_ladder` logged beside it.

**Labels and features (S0.13).** The label is the S0.1 truth of the training tasks' cells, on the
training folds only, as the rescue classifier's y. The features are observable at decision time. At
decision time the classifier reads no released score (R16), and UNKNOWN stays a condition, never a
label for any posterior.

**Status.** It is outside C2 as CLAIMS defines it (C2 is the give-up classifier; A9 and C2's text are
unchanged) and counts toward C2 only through a CLAIMS amendment. It is eligible for list (a) through
K5. Unit tests and its spec pin come before code (checkpoint 2), including the S2 garbage tests and
a test that the classifier never sees a scored task's truth.

**Options:** **(a) build and log it (rec.: it targets the action S3.2 attributes the bound's saving
to)**; (b) skip.

### 2.4 I4: the rescue classifier's decision points on the headline

**Reason (measured).** On the headline in escalate mode (C2's mode) every training decision row (21
to 33 per fold, `out/s5_v4_fits.csv`, `n_decision_rows`) has a later rung that passes (y = 1), so
the Platt map is the constant 0.999999, t equals it, and P < t never holds (`S5_versions.md`, v4).
In accept mode the headline folds have 0 to 17 decision rows and up to 11 out-of-fold give-ups on
training rows. On all-eligible the out-of-fold decisions give up at 170 to 203 points
(`S5_versions.md`, v4).
CLAIMS O1 lets the router learn from the full S0.6 pool's training folds, with no problem of the
scored fold.

**Options:**
- (a) Skip. C2 is scored on `router_v4` as built.
- **(b) `router_v4_pool` (both modes): the rescue classifier, and only it, fitted on the decision
  rows of the all-eligible development population's training folds, every problem of the scored fold
  excluded; the ladders, the table rule and P11's L unchanged; traced over m and L as `router_v4`
  (rec.).** It is C2's component, and the headline's training rows are the measured reason it gives
  up on nothing there.
- (c) (b), with the ladder inputs (q, c) also from the full pool.

**A ruling this needs (I4').** C2 in S7 scores "router v4". If (b) is kept, the user rules which
version S7 scores as C2's v4: `router_v4` as built (rec. unless (b) is kept), or `router_v4_pool`. A9
compares whichever is ruled with v1's family.

### 2.5 I5: σ_γ on the headline (v3, ablation only)

**Reason (measured).** On the headline σ_γ per fold is 0.057 to 0.952, the EM reaches its 50-round
cap in 93% of fits, the simulated recovery is 0.09× and the 90% offset interval covers 58% (median;
S5.1 in `S5_versions.md`; `out/s5_s51_fits.csv`, `out/s5_s51_sim.csv`).

**Options:** **(a) no change (rec.: DP2 is decided and v3 is an ablation; a fit change would only
alter the ablation's rows)**; (b) a logged v3 version with σ_γ fixed at the all-eligible fits'
median, ablation only, which does not re-decide DP2.

### 2.6 I6 and I7: found in the S5 outputs, and the kNN memory residual (S5.6)

**I6, measured, labelled as found by this session** (`out/s5_e2_main_points.csv`, run `main`, gate
seed, headline; the 9.6% is computed from those rows' unrounded costs, 5.3685 against 5.9409 m$):
- S2's LinUCB baseline: acceptance 85.64, cost 5.37 m$/task, above the best single model's 85.13 at
  9.6% lower cost.
- S2's kNN baseline: 83.08 at 4.54.
- Neither is given more information (`given_more_information` is empty for both, and
  `baselines/online.py`): LinUCB reads TF-IDF features of `content_text`, is warm-started on the
  training folds, and online updates only on its own verifier verdicts (PASS 1, FAIL 0, UNKNOWN no
  update). kNN reads the prompt embedding and the training folds' outcomes. Both are comparable with
  v1 on the same scored tasks. Both read per-task text; v1's table reads only the predicted group.
- S3 (DP1a; CLAIMS "Provisional numbers", `out/s3_1_dp1a.csv`): cross-fitted DimensionBest, a
  group-level table, has 0.00 [−0.29, +0.28] points of headroom over the best single model on the
  full filtered pool. The per-task oracle has +16.0 [13.7, 18.4].
- Also measured: v1 accept at m = 0.02 equals `cellbest_pred` in acceptance and cost in every seed,
  so it cannot meet S0.3(c)'s strict saving. CPAT at the best single model's acceptance is not
  defined for v1, v4 or C2's bar, which sit below it.

These are development figures for two S2 baselines, not router versions. Neither is in R2's list.

**I7, the kNN memory residual (plan §2, S5.6).** Condition met: `content_text` covers 100% of the
scored tasks in all three development populations (`s5_5_cp1_coverage.csv`; §6.2).
- (a) Skip (the brief's default).
- **(b) Build and log `router_v1_knn` (both modes): v1's per-group shrunk acceptance per model plus
  a per-task residual, the mean outcome of the model on the k nearest training tasks by the pinned
  MiniLM embedding minus the group's value, shrunk toward 0 with a strength fitted on inner folds; k
  and the strength on a small grid fixed in the spec pin before code (rec.).** I6 is the measured
  reason to consider per-task information. Route Anything C.6's verified-write memory scored below
  DimensionBest (plan §1), which is why it is logged against v1 under K5 and not assumed.

---

## 3. The two lists to freeze

### 3.1 List (a): the candidate list for per-fold selection (open points L1, L2)

The routing procedure the S0.3 gate scores. S0.6: "router versions v1–v4 and their hyperparameter
grids". With no new model only v1's and v4's families are distinct (§0).

**L1, which families:**
- **(a) v1 and v1 accept over the m grid (5 points each; with I1 (a), 8 each), plus every S5.5
  candidate kept by K5 with its grid (rec. with K4 (b)).**
- (b) (a) plus v4 and v4 accept on the two one-dimensional traces of S5 spec §13.3 (8 points each,
  more with I1).
- (c) (a) plus v4 and v4 accept on the full m × L grid (5 × 4 = 20 points each, more with I1).

**L2, modes:**
- **(a) Both modes (rec.).** Accept mode is a policy whose acceptance is still the S0.1 truth, and
  the gate scores whatever is selected. C2 uses escalate only (list (b)).
- (b) Escalate only.

**Never in list (a):**
- the R2 baselines (comparators, not router versions);
- the references given the truth (§13.2 of the S5 spec);
- v2 and v3 (equal to v1 with no new model);
- `router_v4_ladder` (a logged diagnostic for C2's shortfall rule; it costs more than Rule A
  escalated in every seed).

**Fit count in S7.1.** Per candidate: 5 seeds × 5 outer folds × (4 inner fits + 1 refit) = 125 fits.
- L1 (a): 10 candidates, 1,250 fits; 16 with I1 (a), 2,000.
- (b): 26 candidates, 3,250 fits; 38 with I1 (a), 4,750.
- (c): 50 candidates, 6,250 fits.

Plus the comparators inside each inner training set (best single and CellBest-pred: 2 × 5 × 5 × 4 =
200 fits) and each S5.5 candidate's grid. A v4 fit includes the rescue classifier's inner cross-fit.
With §5's sweep option S7a (a), the selection is repeated in 18 sweep runs at the gate seed (one
seed: 25 fits per candidate per run).

### 3.2 List (b): what S7 runs whatever is selected

| Item | Versions (code names) | Population (S7, evaluation tasks only) | Serves |
|---|---|---|---|
| The selected procedure | per-fold selection from list (a), refitted on the four outer training folds | headline complete case (gate); `sensitivity` and all-eligible views beside (R10) | S0.3 gate; SC2 |
| v1's traces | `router_v1`, `router_v1_accept` over the m grid (with I1) | headline | C2's A9 comparison; E2 |
| v4's traces | `router_v4`, `router_v4_accept`: the m trace at L = 2.0 and the L trace at m = 0.02 (with I1's m points); or the ruled I4' version | headline | C2 (O19, A9); E2 |
| Forced ladder and references | `router_v4_ladder` (both modes, L trace); `ladder_perfect_truncation`, `ladder_untruncated` (both modes) | headline | C2's shortfall rule (A9 (2)) |
| E1 | `router_v2_noisy_n6_{gt_probes,verifier}` and `router_v3_{gt_probes,verifier}` in arms A0–A3; A1 and A2 at k ∈ {10, 25, 50, 100}; A3 at caps 10–100; `KMatchedGiven` (A1, A2) and k-matched DimensionBest at the realised k (A3) | headline, `sensitivity`, all-eligible; one task per problem per seed | C1, SC1; v3 as the ablation (DP2 no) |
| E3 | `router_v1`, `router_v1_accept`, `router_v4`, `router_v4_accept` at the default point; `ruleA_escalate_pred`, `fixed_cascade_accept`, `fixed_cascade_escalate`, `best_single` | headline; real mask (main), all-signal variant | SC3 |
| R2 baselines (CLAIMS §6) | 1 `dimension_best` (and k-matched in E1); 2 `dimension_best_cost_aware`; 3 `cellbest_pred` (S0.3(c)); 4 `cellbest_true` (reference); 5 `zero_loss_pred`, `zero_loss_true`; 6 `ruleA_{accept,escalate}_{pred,true}`, `ruleB_{accept,escalate}_{pred,true}` (C2's bar `ruleA_escalate_pred`); 7 `fixed_cascade_accept`, `fixed_cascade_escalate`; 8 `best_single` | every population scored | R2 |
| S2's other baselines | `random`, `always:<model>` (8), `source_best`, `linucb`, `knn` | as S5 | R2 context |
| Released ACRouter | `acrouter_released` on its covered evaluation tasks only, every policy paired there, labelled as a subset | headline ∩ covered | R2 (reproduction context) |

- **Coverage.** ACRouter covered 67 of the 195 headline development tasks. Its coverage of the
  evaluation population is counted in S7 and is not computed now.
- **S5.5 candidates not kept** (K5): logged in `S5_5_versions.md` and not run in S7 (rec.); the
  alternative is to run them in S7 as logged versions beside list (b).

---

## 4. The per-fold selection rule (open point SR)

**Fixed:**
- S0.6 and O7: for each outer fold, the inner folds are the other four outer folds. Each candidate is
  fitted on three inner folds and scored on the fourth, for each of the four. The rule sees only these
  pooled inner scores. The chosen candidate is refitted on all four and scores the outer fold once.
- S0.3: the best single model and CellBest-pred are fitted inside each training set: for the inner
  scores, inside each inner training set of three folds.
- R12: selection is made per seed and per outer fold, never on seed-averaged figures.
- O2: complete case.
- S0.11: the headline population (cascade claims).
- The interface is `stats.cross_fit`'s `select(inner_scores) -> name`.

**Quantities.** On the pooled inner out-of-fold scores (every task of the four inner folds, scored
once), for each candidate x: acceptance A_x (points, S0.1) and cost per task C_x (S0.2, verifier
cost included). The same for the best single model (A_bs, C_bs) and CellBest-pred (A_cb, C_cb), each
chosen and fitted inside every inner training set. gap_bs = A_x − A_bs and gap_cb = A_x − A_cb;
saving_bs = 100 (C_bs − C_x) / C_bs and saving_cb likewise. Tolerance 10⁻⁹.

**Options:**
- **SR1 (rec.): cheapest under S0.3's acceptance conditions, point estimates.** Eligible: gap_bs ≥ −2
  and gap_cb ≥ −2. Choose the eligible candidate with the lowest C_x. S0.3(a)'s and (c)'s savings
  are both relative to comparator costs fixed on the same tasks, so the cheapest eligible candidate
  has the largest saving against both at once.
- SR2: SR1 with the two acceptance conditions on the lower bounds of paired cluster-bootstrap CIs
  over the inner problems (1,000 resamples, `stats.bootstrap`, generator seeded by (seed, outer
  fold)). It has the gate's form but is more conservative, and it favours higher-acceptance
  candidates.
- SR3: acceptance first. Among candidates with saving_cb > 0, choose the highest A_x, ties to the
  lower cost. It trades the other way from SR1.

**The trade-off between SR1 and SR2, for the ruling.** S0.3 judges both gaps on CI lower bounds
(gap lower bound ≥ −2). SR1 tests eligibility on point estimates, so its boundary is the gate's
point boundary, not its CI boundary: a candidate SR1 accepts can sit closer to −2 than the gate's
lower bound allows. I1 (§2.1) adds candidates further along the margin, which is the direction of
that edge. SR2 uses the gate's form on the inner scores. The inner CI comes from four inner folds,
not from the outer fold the gate scores, so neither option reproduces the gate exactly. Each
criterion keeps its own form: the per-fold rule's form is what is ruled here, and the gate's form
(CLAIMS §1.1) is unchanged.
- SR4: no selection. List (a) holds one fixed candidate (`router_v1`, m = 0.02). The nested scoring
  still runs.

**Ties (SR1–SR3).** Equal C_x (within 10⁻⁹ relative): the higher A_x; then the order of list (a) in
the manifest (v1 before v4 before S5.5 candidates, escalate before accept, ascending m, then L);
then the name.

**No candidate qualifies.**
- **(a) The candidate with the highest A_x, ties as above (rec.: it is the closest to meeting the
  acceptance conditions).**
- (b) The ruled default `router_v1` (m = 0.02).

In either case, the number of (seed, outer fold) cells that fell back is reported beside the gate.

**Code (checkpoint 2):**
- `router/sim/selection.py` holds the ruled rule.
- `stats.cross_fit` gains an optional `references` argument. The comparators are fitted and scored on
  the same inner folds, passed to the rule and never selectable. The default `None` leaves S2's
  behaviour and tests unchanged.
- It also gains a development mode whose outer folds are `stats.dev_folds`, for the dry run only.
  Evaluation tasks are still refused without the tag.
- Unit tests on toy inner scores cover eligibility, every tie step, the fallback, that a reference is
  never chosen, and that the rule reads nothing outside the inner scores.

---

## 5. S7's protocol settings to freeze (open point S7a; stream ids)

**Fixed (CLAIMS; S5 spec):**
- seeds 0–4, gate seed 0;
- outer folds from `splits.csv` (`fold_seed{s}`) and inner folds per O7;
- complete case;
- the gate on 2,000 cluster-bootstrap resamples over problems (`N_BOOT_GATE`) and 1,000 elsewhere
  (`N_BOOT`);
- R10's three views (the headline plus the all-tasks and `sensitivity` views beside it);
- the CRUXEval ≥ 0.8 sensitivity, fitted under S0.1 and scored leniently.

**Frozen from S5, run on evaluation tasks only:**
- **E1:** S5 spec §5 and §12.3, with A5, A6 and A8. Three populations restricted to `splits.EVAL`,
  one task per problem per seed, probes from the training folds only. S5's §6 table is reused for
  reporting only, since DP2 is decided.
- **E2:** S5 spec §7 and §13.3. The traced families of list (b), E4 (a)'s matching, the comparators
  including `zero_loss_*`, and C2's row by CLAIMS C2 with A9 (the verdict, now on evaluation scores).
- **E3:** S5 spec §8 and §13.4.
- **The gate:** CLAIMS §1.1 on the selected procedure's outer-fold scores.

**S7a, sweeps (price ×0.5 and ×2 for each model, 16 runs; verifier cost ×10 and ×100; gate seed):**
- **(a) Redo the whole nested selection in each sweep run (rec.: a price change is a change of the
  world the router is fitted in, as ruled for E2 in the S5 spec §7).**
- (b) Keep the main run's per-fold selection and refit only.

**Stream ids for S7 (proposed; registered in `stats.STREAM_IDS` in the commit that adds the
manifest):**

| Id | Stream | Use (S5 counterpart) |
|---|---|---|
| 40 | `s7_e1_random` | E1 A1 probes (32) |
| 41 | `s7_e1_stratified` | E1 A2 probes (33) |
| 42 | `s7_e1_variant` | E1 one task per problem (34) |
| 43 | `s7_probe_draw` | E1 A3 calibration probes (21) |
| 44 | `s7_e3_noise` | E3 noise (35) |
| 45 | `s7_label_shuffle` | one-sided shuffled-label check on evaluation scores, if ruled (11) |
| 46–49 | spare | |

S2's statistical and baseline streams stay S2's, because they are part of those definitions:
`probe_draw` 3 (k-matched DimensionBest's own draw in E1's A3, an R2 baseline), `random_baseline` 5,
`bootstrap_task` 6, `bootstrap_cluster` 7, `tie_break` 8, `route_mixture` 10. `dev_folds` (9) is
not used in S7.

**Outputs:** `router/experiments/out/s7_*`, named in the manifest and byte-reproducible.

---

## 6. S5.6: the conditions for the deferred parts (measured, not built)

Plan §2: "Deferred until there is evidence they help: Thompson sampling (only if the pass threshold
binds) and the kNN memory residual (only once prompts cover ≥ 95% of tasks)." Plan S5.6 adds Fisher
anchors on LLMRouterBench. This section fixes how each condition is measured, before the
measurement. Nothing is built. The **default is skip** (brief), and a part is built only if the
user rules it in.

### 6.1 Thompson sampling: does the pass threshold bind? (open point T1)

**The threshold.** Plan §1: "With a perfect verifier, trying Qwen3-Max before Opus pays off at
P(pass) > 4.5%, so a predicted-pass threshold rarely binds." In the router as built this is the
cheap-first test of `policy.cheap_first_ladder` (S4.5; S5 spec §3, §12.2). Walking the candidates
cheaper than the current first rung in descending cost, a candidate j goes in front iff
q_j > c_j / c_first, where q_j is the group's shrunk frequency of the ladder stopping at j (PASS,
plus UNKNOWN in accept mode) and c_j, c_first are the group's mean verified costs. Thompson sampling
would replace the point estimate q_j by a posterior draw. It can change a decision only where the
posterior of q_j puts real mass on both sides of c_j / c_first.

**What "binds" means (T1; fixed before the measurement).**
- **(a) A test binds when c_j / c_first lies inside the 90% central interval of the Jeffreys
  posterior Beta(S_j + ½, n_g − S_j + ½) on the group's own training counts (rec.).** S_j is the
  number of the group's training tasks whose stop event holds for model j, and n_g is the group's
  training task count. A binding test is one whose outcome a posterior draw could plausibly flip.
  The Jeffreys interval does not depend on the shrinkage strength κ_q. κ_q is infinite in some fits
  (every group pooled), and a shrunk posterior would then have no group-level spread to sample.
- (b) The same with the interval of the shrunk posterior Beta(S_j + κ_q p_j, n_g − S_j +
  κ_q (1 − p_j)), where p_j is the pool rate. It is undefined when κ_q = ∞ (counted as not
  binding). Reported beside (a).
- (c) A count only: tests where q_j > 0 and the test fails (the threshold, not a zero rate,
  excludes the rung). Reported beside (a). It says how often the threshold acts, not whether
  sampling could change the outcome.

**Unit and scope.** One test is one (population, seed, fold, mode, group, candidate model j)
visited by the walk, at the c_first current at that step. It covers the three development
populations of S4 and S5 (headline, `sensitivity`, all-eligible with an X13 record; complete case),
seeds 0–4, `stats.dev_folds`, both modes, fitted on the four training folds exactly as
`RouterV4.fit` builds its ladders. Under escalate, a group with no verifier signal has q_j = 0 for
every candidate by construction (S5 spec §3), so the shares are reported per population and per
mode, and with the no-signal groups counted separately.

**Reported:** per (population, mode), over all seeds and on the gate seed: the number of tests;
tests passed and failed; tests binding under (a) and (b); (c); the number of fits with at least one
binding test; and the number of distinct ladders a binding test could produce (the walk recomputed
with that one test's outcome reversed). A check confirms that the ladders the script builds equal
`RouterV4.fit`'s `chosen["ladders"]` on every gate-seed fold.

**Decision rule (T1', rec.).** S5.6's condition is "met" for a population and mode when at least
one gate-seed fit has a binding test under (a). If it is met, building Thompson sampling becomes an
S5.5 candidate for the user to rule on. If not, it is skipped and the measurement is recorded.

### 6.2 kNN memory residual: prompt coverage (open point T2)

**Condition:** prompts cover ≥ 95% of tasks. **Measured (S1.5,
`out/s1_5_prompt_join.json`, `join_eligible`):** 5,555 of 5,626 eligible tasks joined (98.74%).
Every family is at 100% except `swebench` (0 of 71), which is outside the headline set. Every
headline family (CRUXEval, HumanEval-X Python, HumanEval completion) is at 100%. The script
recounts `content_text` coverage on each development population's scored tasks (§6.4).

The condition is a gate on whether the part may be considered, not evidence that it helps. Options
and the recommendation are in §2.6, where the reason for considering it is stated from measured
figures.

### 6.3 Fisher anchors on LLMRouterBench (open point T3)

**Status (measured or ruled, no new run):**
- Plan §1: with 7 known models and complete binary data, a 1PL item bank on CodeRouterBench has 8
  distinct difficulty levels, so Fisher selection cannot be tested there.
- The 2026-11-10 quick check (`out/m3_fisher_synthetic.txt`): with item parameters fitted from 7
  respondents, Fisher selection's ability error is 0.445 against random's 0.455 at k = 10 (0.327 vs
  0.394 at 25, 0.241 vs 0.320 at 50). With the true item parameters it is 0.187 vs 0.420. The gain
  needs item parameters the 7-model fit does not give.
- S5.1: the hierarchical model is within −0.007 to +0.012 nats per task of the lookup Beta at
  k ≥ 10, and DP2 is no. The routing model is the shrunk lookup table, which has no item parameter
  for Fisher selection to use.
- S5 spec O3 (ruled (a)): C1's two corpora are CodeRouterBench (replay) and the live web-dev set.
  LLMRouterBench is not one of C1's corpora.
- **Leak risk:** LLMRouterBench's HumanEval, MBPP and LiveCodeBench tasks share problems with
  CodeRouterBench through the `splits` namespace (S1.8: source keys mapped by text for all 2,693
  tasks). Any LLMRouterBench run would have to exclude every problem in CodeRouterBench's
  evaluation population, or it leaks evaluation problems into development (R13, R14).

**Options (T3):** (a) skip (rec.: the routing model has no item parameters, LLMRouterBench is not a
C1 corpus by ruling O3, and the quick check shows no gain from fitted parameters); (b) run it as an
exploratory side analysis on LLMRouterBench problems outside CodeRouterBench's evaluation
population, never in list (a) or (b).

### 6.4 The checkpoint 1 read-out script

`router/experiments/s5_5_cp1.py` (read-only; no router version is built and nothing is scored on
evaluation tasks). It writes:
- `out/s5_5_cp1_thompson.csv` (one row per test of §6.1) and `out/s5_5_cp1_thompson_summary.csv`;
- `out/s5_5_cp1_coverage.csv`: `content_text` coverage per development population and family;
- `out/s5_5_cp1_keep.csv`: the keep-rule read-outs of §1, from `out/s5_e1_*.csv`,
  `out/s5_v4_seeds.csv` and `out/s5_e2_main_matched.csv`;
- `out/s5_5_cp1_grid.csv`: every traced v1 and v4 point of E2's main run in S0.3's terms (gap and
  saving against `best_single` and `cellbest_pred` in the same seed), from
  `out/s5_e2_main_points.csv`.

Every CSV is byte-identical over two runs. No random draw is made, so no stream id is used.

### 6.5 Results of the measurement (2026-11-29, `s5_5_cp1` at `eabc53c`)

**Check.** The script's ladders equal `RouterV4.fit`'s on all 30 gate-seed fits (3 populations × 5
folds × 2 modes). Every CSV is byte-identical over two runs.

**T1, the Thompson condition** (`out/s5_5_cp1_thompson_summary.csv`, rows `groups =
signal_groups`; groups with a verifier signal, where q_j can be estimated):

| Population | Mode | Tests, all seeds | Binding (a), all seeds | Gate seed: tests / binding (a) / binding (b) | Gate-seed fits with a binding test (a) | Distinct alternative ladders (gate seed) |
|---|---|---|---|---|---|---|
| headline | escalate | 306 | 140 | 62 / 27 / 27 | 5 of 5 | 13 |
| headline | accept | 306 | 147 | 62 / 31 / 27 | 5 of 5 | 16 |
| `sensitivity` | escalate | 607 | 221 | 122 / 44 / 43 | 5 of 5 | 22 |
| `sensitivity` | accept | 607 | 194 | 122 / 37 / 23 | 5 of 5 | 21 |
| all-eligible | escalate | 1,209 | 567 | 242 / 115 / 93 | 5 of 5 | 54 |
| all-eligible | accept | 1,209 | 513 | 242 / 105 / 93 | 5 of 5 | 57 |

- On the headline every binding test is in HumanEval completion or HumanEval-X Python. CRUXEval (no
  signal) has none, so on the headline the all-groups rows equal the signal-group rows (gate seed:
  92 tests, 27 binding under escalate, 31 under accept).
- **No-signal groups are structural, not uncertain, in both modes.** Under escalate a cheaper rung's
  q_j is 0 there by construction (no PASS can occur). Under accept it is 1 for every available rung
  (every UNKNOWN stops the ladder). The Jeffreys interval on S_j = 0 or S_j = n_g with a small n_g
  still covers ratios near 0 or 1. That gives "binding" tests over all seeds of 64 (all-eligible) and
  69 (`sensitivity`) under escalate, and 38 and 25 under accept, with 0 on the headline in both
  modes. They are in the `all_groups` rows and are not counted toward T1' (change log).
- **(c) carries no information here.** Shrinkage pulls every q̂_j toward the pool rate (κ_q is
  finite), so every failed test has q̂_j > 0 and (c) equals the failure count.

**T1' (§6.1, applied to signal groups only; change log): the condition is met** for every
population and mode. Every gate-seed fit has at least one binding test under (a) in a signal group.
The verdict is the same over all groups. Thompson sampling is therefore an S5.5 candidate for the
user to rule on.

**Context for that ruling (measured).** On the headline the ladder column is never chosen under Rule
A: `router_v4` decides every task as v1 in every E2 run. A different ladder therefore changes no
headline decision of `router_v4`. It would change `router_v4_ladder`'s, and the ladders of I3 or I4
if one of them is kept and its ladder is chosen.

**Options (T1-build):**
- **(a) Skip (rec.).** On the headline it acts only on a column Rule A does not choose. Sampling also
  makes a frozen configuration's per-task decisions depend on a draw beyond the fold assignment,
  which needs its own stream and widens seed-to-seed variation. Revisit only if a kept candidate's
  ladder is chosen on the headline.
- (b) Build `router_v4_ts` (the cheap-first test on a posterior draw of q_j from the group's Beta),
  logged under K5, with stream 38.

**T2, coverage** (`out/s5_5_cp1_coverage.csv`): `content_text` covers 195 of 195 headline, 279 of
279 `sensitivity` and 459 of 459 all-eligible scored tasks, 100% in every family. The condition is
met. The ruling is I7 (§2.6).

**T3, Fisher anchors:** no measurement beyond §6.3; rec. (a), skip.

---

## 7. Names, files and stream ids

| What | Path or id |
|---|---|
| This spec; the versions log | `docs/research/S5_5_spec.md`; `docs/research/S5_5_versions.md` (created with the first S5.5 run) |
| Checkpoint 1 read-outs | `router/experiments/s5_5_cp1.py` → `out/s5_5_cp1_*.csv`; test `tests/router/test_s5_5_cp1.py` |
| S5.5 candidate runs | `router/experiments/s5_5_<candidate>.py` → `out/s5_5_<candidate>_*` (for example `s5_5_grid`, `s5_5_uacc`, `s5_5_pool`, `s5_5_knn`) |
| The selection rule | `router/sim/selection.py`, used through `stats.cross_fit(..., select=..., references=...)` |
| The dry run of S7.1 on the development split | `router/experiments/s5_5_dryrun.py` → `out/s5_5_dryrun_*` |
| The freeze manifest | `docs/research/S7_frozen.md` (prose) and `router/experiments/s7_frozen.json` (machine-readable; the S7 code reads only this) |
| The S7 entry point | `router/experiments/s7_run.py`: list (a), list (b), the selection rule's module and commit, the settings of §5 and the stream ids, all read from `s7_frozen.json`. It refuses evaluation tasks unless called for S7 with the reviewer's tag (`stats.cross_fit`'s existing check) |
| S5.5 stream ids | 37 `s5_5_sim` (simulated data in S5.5 unit tests); 38 `s5_5_ts` (only if T1-build (b) is ruled); 39 spare. Each is registered with its first use. 30 stays unused |
| S7 stream ids | 40–49 as proposed in §5, registered in the manifest's commit |

---

## 8. Open points (summary)

| # | Point | Options | Rec. |
|---|---|---|---|
| K2 | v2's keep rule (§1.1) | (a) vs A0, A7 shape; (b) vs A0, S0.3(c) shape; (c) vs k-matched DimensionBest; (d) "always built" | (d), with (a)'s figures reported: v2 (N6) is S7's onboarding layer |
| K4 | v4's keep rule (§1.3) | (a) plan text; (b) A9-consistent; (c) vs v1 by population; (d) plan text at the default point | (b) on the headline: not kept; v4 in list (b) only; plan text proposed |
| K5 | Keep rule for S5.5 candidates (§1.4) | (a) A7 shape vs base; (b) matched saving vs `cellbest_pred` above v1's; (c) no filter | (b) |
| I1 | m grid (§2.1) | (a) add {0.15, 0.20, 0.30}; (b) (a) plus {0.03, 0.07}; (c) none | (a) |
| I2 | Price robustness (§2.2) | (a) report only; (b) cost-relative margin | (a) |
| I3 | Accept on UNKNOWN, V5 (§2.3) | (a) build `router_v4_uacc`; (b) skip | (a), outside C2 |
| I4 | Rescue classifier's training pool (§2.4) | (a) skip; (b) `router_v4_pool`; (c) (b) plus pooled ladder inputs | (b) |
| I4' | Which v4 S7 scores for C2 | `router_v4`; `router_v4_pool` | `router_v4` unless I4 (b) is kept |
| I5 | σ_γ (§2.5) | (a) no change; (b) fixed-σ_γ ablation | (a) |
| I7 | kNN memory residual (§2.6, S5.6) | (a) skip; (b) build `router_v1_knn` | (b) |
| L1 | List (a) families (§3.1) | (a) v1; (b) plus v4's traces; (c) plus v4's grid | (a), with K4 (b) |
| L2 | List (a) modes | (a) both; (b) escalate only | (a) |
| L3 | S5.5 candidates not kept, in S7 | not run; run as logged versions | not run |
| SR | Selection rule (§4) | SR1–SR4; fallback (a) highest acceptance or (b) `router_v1` | SR1 with fallback (a); the trade-off against SR2 (point boundary vs the gate's CI form) is stated in §4 for the ruling |
| S7a | Sweeps and selection (§5) | (a) redo the selection per run; (b) hold it | (a) |
| ST | S7 stream ids 40–45 (§5) | as proposed; S2's baseline and statistics streams (3, 5–8, 10) unchanged | as proposed |
| T1 | "Binds" (§6.1) | (a) Jeffreys interval; (b) shrunk interval; (c) count | (a), signal groups only; met in every population and mode (§6.5) |
| T1-build | Thompson sampling | (a) skip; (b) build `router_v4_ts` | (a) |
| T3 | Fisher anchors on LLMRouterBench (§6.3) | (a) skip; (b) exploratory, evaluation problems excluded | (a) |

---

## 9. Checkpoint 2 pins (after the ruling of 2026-11-29)

_Committed before any checkpoint 2 code. The rulings are the reviewer's check of checkpoint 1,
approved by the user (brief, "Reviewer check of checkpoint 1"). Each pin below fixes what §1–§5
left open for the build. A change after this commit needs a dated change-log entry._

### 9.0 Rulings in force

- **Accepted as recommended:** K2 (d), K4 (b), I1 (a), I2 (a), I4 (b), I5 (a), I7 (b), L1 (a),
  L2 (a), L3 (S5.5 candidates not kept are not run in S7), S7a (a), ST, T1 (a) on signal groups,
  T1-build (a) (no Thompson sampling), T3 (a) (no Fisher anchors).
- **I3 (a):** build `router_v4_uacc` with a joint loss budget (§9.2).
- **I4':** decided in this checkpoint from the figures, and labelled as chosen after development
  figures. If `router_v4_pool` becomes C2's v4, CLAIMS text is needed before S7 (proposed in the
  Outcome, not edited here).
- **SR: SR2** (§4), with its own bootstrap stream (§9.5).
- **K5: (d)**, a keep rule in the selection rule's own terms (§9.6).
- **K4's plan text** goes to the user with the S5 merge.
- **Added:** the manifest names the frozen S2.5 cell predictor and the pinned MiniLM embedding, each
  with its sha256. The S7 entry point checks that the tag points at the manifest's commit and that
  the manifest's sha256 matches (§9.7).

### 9.1 I1: the extended margin grid

- **Grid:** `MS_EXT = (0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)`.
- **Where it applies:** v1 and v1 accept; v4 and v4 accept on the m trace at L = 2.0 (the L trace
  at m = 0.02 is unchanged, {0.5, 1, 2, 4}); and every S5.5 candidate family (§9.2–§9.4).
- **K4 (b) is re-applied on the extended traces, not carried over.** E4 (a)'s matching
  (`s5_e2.select`) against `fixed_cascade_escalate`, on the headline, seeds 0–4, gate seed with
  paired CIs. v4 is kept only if its matched saving is strictly above v1's (tolerance 10⁻⁹) in the
  gate seed. The "0 tasks differ" figure was measured up to m = 0.10 only: at larger m Rule A may
  choose the ladder, so v4 is no longer assumed to equal v1. The per-point
  `n_tasks_decision_differs_from_v1` is reported.
- C2's matching against `ruleA_escalate_pred` is reported over the extended traces beside it
  (E2's other comparators too). That is a development figure, not C2's verdict.
- Script: `router/experiments/s5_5_grid.py` → `out/s5_5_grid_{points,matched,k4}.csv`. No random
  draw beyond the S2 streams E2 already uses.

### 9.2 I3: `router_v4_uacc` (accept on UNKNOWN, escalate base, outside C2)

The cycle in §2.3 (the ladder's q depends on the accept threshold, and the threshold is tuned on
the ladder's walks) is broken by a classifier over cells, not over walk positions. Two changes from
§2.3's sketch, for that reason:
- the features carry no rung history;
- the task text is TF-IDF, as in the rescue classifier, not the MiniLM embedding. One text
  representation serves both of v4's classifiers.

**Fit (training folds only):**
1. v1's parts in escalate mode (`RouterV1(ESCALATE, margin).fit_parts`).
2. **The accept classifier.** Rows: every (training task, model) cell whose verdict is UNKNOWN, for
   all eight models; the rows do not depend on any ladder. Label: that cell's S0.1 success (the
   training truth, O1). Features: the task's group (the true family on training rows; the predicted
   group at decision time), a `model=<m>` token, and the task's `content_text` as TF-IDF with the
   rescue classifier's settings (`rescue.RescueClassifier`: word 1–2 and char_wb 2–5 grams,
   logistic regression C = 10, random_state 0). Out-of-fold raw predictions over inner folds
   grouped by problem (`difficulty.grouped_folds`); Platt calibration on them; the final classifier
   is fitted on every row. A single-label case gives a constant prediction (as the rescue
   classifier).
3. **The accept threshold.** Candidates `T_ACC = {0.05, 0.10, …, 0.95, 0.99}` plus "never"
   (1 + 10⁻⁹). For each candidate, from the lowest up:
   - a training UNKNOWN cell is accepted when its calibrated out-of-fold P ≥ t_acc;
   - q_j per group is the shrunk frequency of (PASS or accepted UNKNOWN) for model j, with its own
     ANOVA kappa (as v4's q);
   - the ladders follow from `policy.cheap_first_ladder` with v4's target and verified costs;
   - each training task walks its group's ladder, stopping at a PASS, at an accepted UNKNOWN, or at
     the last rung (whose output is accepted);
   - loss_acc = 100 × (the success rate of the same ladder walked with escalate on every UNKNOWN
     and no give-up, minus the success rate of this walk), over the training tasks.

   t_acc* is the lowest candidate with loss_acc ≤ 2.0 points (10⁻¹² tolerance). "Never" always
   qualifies (loss 0), and then the ladders are v4's escalate ladders.
4. **The rescue classifier on the uacc walks, with the remaining budget.** Its decision rows are
   rungs that do not end the walk with a later rung available: a FAIL, or an UNKNOWN that was not
   accepted. It is fitted as v4's (`rescue.fit_rescue`), with `max_loss = 2.0 − loss_acc(t_acc*)`
   measured against the uacc walk with no give-up. **Joint budget:** the two losses add, so the
   total loss against the escalate walk with no give-up is at most 2.0 points out of fold on the
   training tasks. Order: the accept threshold first, then the rescue threshold.
5. **The menu.** The ladder's training acceptance and cost per task follow the walk with the
   out-of-fold accept and give-up decisions, shrunk with v1's kappa toward its pool value. It is one
   more menu candidate, and Rule A with margin m chooses (as v4, S5 spec §12.2).

**At decision time,** on the ladder:
- PASS: accept.
- UNKNOWN with a later rung: accept when the final classifier's calibrated P ≥ t_acc*. Otherwise
  the rescue classifier decides (give up when P < t, else the next rung).
- FAIL with a later rung: the rescue classifier decides.
- The last rung: accept.

Off the ladder, v1's policy.

**Logged versions:**
- the family over `MS_EXT` at the joint L = 2.0: `router_v4_uacc`, `router_v4_uacc_m0.15`, …;
- the forced variant `router_v4_uacc_ladder` (m = 0.02; the ladder in every group whose ladder has
  two or more rungs), beside it.

**Recorded per fold:** the accept classifier's rows and positives per family, t_acc*, loss_acc,
the rescue t, the ladders and the groups whose ladder was chosen.

**Stop condition for the pin.** If the accept classifier has no training rows in CRUXEval (the
no-signal family where S3.2 puts the saving), the pin does not do what I3 is for. The run is then
reported as such and not carried to K5.

C2 is unchanged: C2 is the give-up classifier, and `router_v4_uacc` counts toward C2 only through a
CLAIMS amendment.

### 9.3 I4: `router_v4_pool` (the rescue classifier trained on the all-eligible pool, both modes)

**The pool.** The router is constructed with the all-eligible development population (complete
case, X13 record: `s4_v1.inputs()["mats"]["all_eligible"]`). Its training rows are the pool tasks
whose problem is not in `ctx.exclude_problems`:
- `run_dev` sets that to the scored fold's problems;
- the nested driver (§9.5) sets it to every problem of the scored population outside the training
  set, so the inner fits never see the outer fold;
- S7 uses the all-eligible evaluation population restricted to the outer training folds
  (`splits.csv`, by problem; recorded in the manifest).

The headline is a subset of all-eligible (195 of 459 tasks), so the headline training tasks are
inside the pool.

**Fit:**
1. Everything as `router_v4` (same mode) on the headline training matrix: v1's parts, the ladders,
   the walks, the ladder's menu entry and Rule A. Only the rescue classifier and its threshold
   change.
2. **Decision rows from the pool.** v4's ladder rule (`cheap_first_ladder` with v4's q and c) is
   fitted on the pool's training rows for every pool group. Each pool task walks its own group's
   pool ladder, and its decision rows are `rescue.decision_rows` of those walks. These ladders only
   generate rows. Routing uses the headline-fitted ladders.
3. **Out-of-fold predictions.** Inner folds come from `difficulty.grouped_folds` over the pool's
   training problems. For each inner fold, the classifier (`RescueClassifier`, unchanged features)
   is fitted on the pool rows of the other folds. It predicts the pool rows of that fold and the
   headline training decision rows (on the headline ladders) whose problem is in that fold. No row
   is predicted by a classifier that saw its problem.
4. **Platt calibration on the pool's out-of-fold rows** (their labels vary). The headline's escalate
   rows are all y = 1 (§2.4), and Platt on them alone is the constant map that gave v4 no decision
   points.
5. **t on the headline training walks** (`rescue.choose_t` on the headline rows' calibrated
   out-of-fold predictions, L = 2.0), so the loss stays in headline points.
6. The final classifier is fitted on every pool training row.

**Logged versions:** `router_v4_pool` and `router_v4_pool_accept` over `MS_EXT` at L = 2.0.

**Recorded per fold:** pool rows and positives, headline rows, the Platt map, t, out-of-fold
give-ups on headline training rows.

**Test:** no row from a scored-fold problem reaches the classifier or its calibration.

### 9.4 I7: `router_v1_knn` (v1 plus a per-task kNN residual, both modes)

**Fit:**
1. v1's parts in the same mode: the menu (the direct columns and the fixed cascade), the shrunk
   group table a_gj, kappa and the group predictor.
2. Per training task t and every menu column j (direct and cascade): A_tj, the 0/1 training outcome
   of column j (`common.policy_outcomes`).
3. **The residual.** For a task x with predicted group g, the K nearest training tasks by cosine
   similarity of the pinned MiniLM embedding of `content_text` (`ctx.embed`; a stable sort, ties to
   the earlier training row). Then:
   - m̄_xj = the mean of A_tj over those K neighbours;
   - â_xj = clip(a_gj + w (m̄_xj − a_gj), 0, 1), with w = K / (K + λ).
4. **K = 10**, S2's kNN k. It is fixed, not a list (a) hyperparameter.
5. **λ is fitted in every fit** from {0, 2.5, 10, 40, ∞} (∞: w = 0, which is v1). It minimises the
   out-of-fold Brier score Σ (â_tj − A_tj)² over the training tasks and menu columns. The inner
   folds are grouped by problem (`difficulty.grouped_folds`). For a held-out inner fold, the table
   a_gj (with v1's kappa estimator) and the neighbours come from the other inner folds, and g is the
   task's true group (training labels, O1). Ties go to the larger λ.
6. Costs stay the group means c_gj (no residual on cost).

**At decision time:**
- With text: â_x (the residual applied per column), and then Rule A with margin m over the menu
  (`lookup.choose(â_x, c_g, n_direct, m)`).
- With no text, or an unknown predicted group: v1's pool row.

**Logged versions:** `router_v1_knn` and `router_v1_knn_accept` over `MS_EXT`.

**Recorded per fold:** λ, w, and the share of scored tasks whose choice differs from v1's in the
same mode and at the same m.

### 9.5 SR2 as code

- **Module:** `router/sim/selection.py`. The rule `sr2(inner, refs, info)` returns the chosen name
  and a record.
- **Quantities (§4).** For each candidate x, on the pooled inner out-of-fold scores:
  - acceptance A_x (points) and cost per task C_x;
  - the paired gaps against `best_single` and `cellbest_pred`, each fitted and scored on the same
    inner folds.
- **Eligibility:** the lower bound of the 95% percentile interval (`CI_LEVEL`) of each gap is
  ≥ −2 − 10⁻⁹, for both comparators.
- **The bootstrap.** Cluster bootstrap over the inner tasks' problems, 1,000 resamples (`N_BOOT`).
  One matrix of resample weights is drawn per (seed, outer fold), from
  `SeedSequence([seed, 46, outer_fold])`, stream 46 `s7_select_boot`. It is shared by every
  candidate and both comparators, so adding a candidate cannot move another candidate's interval.
  `stats.rng` gains an optional key after the stream id; the default is unchanged.
- **Choice:**
  - among the eligible candidates, the lowest C_x;
  - ties (|C_x − C_min| ≤ 10⁻⁹ × C_min): the higher A_x, then the manifest order, then the name.
- **Fallback (a):** if no candidate is eligible, the highest A_x; ties go to the lower C_x, then the
  manifest order, then the name. The record flags the fallback.
- **The record:** for every candidate, A_x, C_x, both gaps and their lower bounds, and eligibility.
- **`stats.cross_fit` changes:**
  - **`references`:** candidates fitted and scored on the same inner folds and refitted on the four
    outer training folds. They are never selectable. When it is given, the rule is called as
    `select(inner, refs_inner, info)`, where `info` holds the seed, the outer fold and the inner
    tasks' problem ids. A rule may return a name or (name, record).
  - **`dev=True`:** the outer folds are `stats.dev_folds(task_ids, seed)`. Evaluation tasks are
    refused whatever `frozen` and `tag` say (`dev_folds` refuses them).
  - **The result** gains the selection records, the references' outer scores, and the scoring
    function each candidate used.
- **Stream 46 is registered at its first use,** in the commit that adds `selection.py`. This
  changes §5, which registered the S7 ids in the manifest commit, and the change is logged. Ids
  40–45 are registered in the manifest commit as ruled.

### 9.6 K5 (d): the keep rule for `router_v4_uacc`, `router_v4_pool` and `router_v1_knn`

- **Where:** the headline development split, `stats.dev_folds`, seeds 0–4 (`run_dev`). The gate
  seed (0) decides; seeds 1–4 are reported beside.
- **Eligibility:** for each traced point of a family, SR2's eligibility (§9.5) on the scored
  development folds' outcomes against `best_single` and `cellbest_pred` of the same seed. The weights
  come from `SeedSequence([seed, 46, 100])`; key 100 marks the keep rule, and 0–4 are the outer
  folds.
- **Cheapest eligible point:** the family's eligible point with the lowest cost per task, ties as
  in SR2.
- **The rule:** kept if the candidate family's cheapest eligible point is strictly cheaper than v1's
  family's cheapest eligible point in the same mode: C_cand < C_v1 × (1 − 10⁻⁹).
  - v1's family is the 8-point `MS_EXT` grid.
  - `router_v4_uacc` is compared with v1 escalate.
  - A family with no eligible point is not kept. If v1's family has no eligible point and the
    candidate's has, the candidate is kept.
- **Logging:** every point's eligibility and the decision go to `S5_5_versions.md`, kept or not.
- **Script:** `router/experiments/s5_5_cands.py {uacc|pool|knn}` → `out/s5_5_<candidate>_*.csv`
  (§7's per-candidate naming, from one script). Every built version also gets:
  - all S2 metrics at the gate seed (`s2_baselines.row`);
  - paired CIs against the S4 references and against v1 in the same mode;
  - the real-data garbage test and the one-sided shuffled-label check (`N_SHUFFLES`) at m = 0.02.

### 9.7 The manifest and the S7 entry point

**Files:** `router/experiments/s7_frozen.json` (machine-readable; the S7 code reads only this) and
`docs/research/S7_frozen.md` (prose; it states the JSON's sha256). The JSON holds:
- **list (a)**, in manifest order: v1 before v4 before the S5.5 candidates, escalate before accept,
  ascending m, then L. Each entry has its name, family, constructor and parameters.
- **list (b)** (§3.2, with the K2, K4 and I4' outcomes), by code name.
- **The selection rule:** its module and function, the commit that added it, its file's sha256,
  stream 46 and its key, `N_BOOT`, the −2 threshold, the ties and the fallback.
- **The S7 settings (§5):** seeds, the gate seed, the resample counts, the folds, the populations
  and views, and the sweeps (S7a (a)).
- **The stream ids** 40–46.
- **The baselines,** by code name.
- **The cell predictor (CLAIMS O3):** the S2.5 frozen predictor, trained on the headline development
  split. Its fingerprint, recomputed by the entry point before use and never pickled:
  - the training record's sha256, as `s2_baselines.predictor_report` computes it;
  - its settings and the sklearn version;
  - the sha256 of its predicted probabilities on its training texts (rounded to 10⁻⁹).
- **The embedding:** MiniLM's repository, revision and every file's sha256, equal to
  `embeddings.MINILM_SHA256` (tested).
- **The output names.**

**For the reviewer, not resolved here:** S4's P2 (a) has v1 and the predicted-cell comparators refit
the predictor on each training fold of the scored population. CLAIMS O3 freezes the S2.5 predictor
with the candidate list. The manifest records the frozen predictor and states which reading S7 uses
(the Outcome gives the options). The development dry run cannot use a predictor trained on the
development split, because the development split is its scored population. It therefore refits per
training set (P2 (a)), and this is labelled.

**The entry point (`router/experiments/s7_run.py`):**
- It loads the JSON and builds list (a), the selection rule and the references from it alone.
- `verify(tag)`:
  - the tag resolves to commit C;
  - the JSON at C (`git show C:<path>`) has the sha256 of the loaded file;
  - C is the last commit that changed the JSON (`git log -1 C -- <path>`), so the tag points at the
    manifest's commit;
  - `selection.py`'s sha256 equals the manifest's;
  - the cell predictor's fingerprint and MiniLM's files match.

  Any mismatch stops the run.
- **Dev mode:** the dry run calls the same builders through `stats.cross_fit(dev=True)`.
- **S7 mode:** it calls `cross_fit(frozen=True, tag=tag)` only after `verify(tag)`.
- **Tests:**
  - the entry point reads the candidate list only from the manifest (a toy manifest changes what is
    built);
  - it refuses evaluation tasks without a verified tag;
  - the manifest's lists equal the rulings.

---

## Change log

- 2026-11-29: §0 and §6.1–§6.4 committed (`266ddac`) before the read-out script.
- 2026-11-29 (after the read-out run, `eabc53c`): §6.4 named one keep-rule file,
  `s5_5_cp1_keep.csv`. The script writes three for clarity: `s5_5_cp1_keep_v2.csv`,
  `s5_5_cp1_keep_v4.csv` and `s5_5_cp1_keep_matched.csv`. Nothing else in §6.4 changed. The no-signal
  split of §6.1 is reported with a per-test flag (`group_has_signal`: whether any known model's cell
  in the group's training tasks had a verifier run).
- 2026-11-29: §1–§5, §6.5, §7 and §8 written after the read-out (they quote it) and before any S5.5
  candidate code.
- 2026-11-29 (advisor check of checkpoint 1, before the review; one commit):
  - **T1' narrowed after the run.** §6.1 committed T1' over all tests. §6.5 now applies it to groups
    with a verifier signal only, because in no-signal groups q_j is fixed by construction (0 under
    escalate, 1 under accept) and the Jeffreys interval's width there is not uncertainty about q_j.
    This is a change to a committed rule made after the measurement. It does not move the verdict:
    the condition is met in every population and mode under both readings, and the headline has no
    no-signal binding test. The script's summary gained the `signal_groups` rows (`groups` column);
    the all-groups rows are unchanged, and both runs are byte-identical.
  - §0's sourcing sentence corrected: only the keep-rule, grid, coverage and S5.6 figures come from
    `s5_5_cp1`. The other figures now carry inline sources (I6's 9.6%, DP1a, σ_γ, the rescue rows).
  - §2.4: the headline's "21 to 33 decision rows, all y = 1" holds in escalate mode. Accept mode's
    figures were added (0 to 17 rows, up to 11 out-of-fold give-ups).
  - §2.6: it now states that LinUCB and kNN are not given more information (checked in
    `baselines/online.py` and `given_more_information`), so I6's comparison with v1 holds.
  - §4: the SR1/SR2 trade-off (the point boundary against the gate's CI form) is stated for the
    ruling.
  - §5: k-matched DimensionBest's own draw in E1's A3 stays on S2's `probe_draw` (3), per §5's own
    rule that baseline streams stay S2's. The proposed S7 ids are 40–45; 46–49 are spare.
- 2026-11-29 (checkpoint 2 pins, §9, before any checkpoint 2 code):
  - The rulings of the checkpoint 1 review are recorded in §9.0.
  - §2.3's sketch of `router_v4_uacc` is changed in two places. The accept classifier has no
    rung-history feature, and it reads TF-IDF text, not the MiniLM embedding. The reason: the
    ladder's q depends on the accept threshold, and a history feature would make the threshold
    depend on the ladder.
  - Order: SR2's eligibility function is built and tested before K5 (d) is applied, because K5 (d)
    is defined through it. The go-ahead lists the selection code after the keep rules.
  - Stream 46 (`s7_select_boot`) is registered at its first use, in the commit that adds
    `selection.py`. §5 had registered every S7 id in the manifest commit. Ids 40–45 are unchanged.
  - §7 named one script per candidate. One script, `s5_5_cands.py`, takes the candidate as an
    argument and writes `out/s5_5_<candidate>_*`.
- 2026-11-29 (checkpoint 2, after the runs; no pin is changed):
  - The real-data one-sided shuffled-label check for each S5.5 candidate is written to the
    candidate's outputs (`s5_5_<candidate>_shuffled.csv`). It is not a pytest test, because a test
    run would repeat 20 shuffles per version. The real-data garbage test and the toy shuffled-label
    tests are in pytest.
  - `router_v4_uacc`: when the accept step raises the training success rate, loss_acc is negative.
    The rescue budget is then 2.0 − loss_acc, above 2.0, and the joint loss is still at most 2.0,
    as §9.2 states.
  - The new fits are listed in `guards.NOT_ITEM_FITS` (no item parameter), as the S4.6 scan
    requires.
  - `s7_run.run_s71` verifies the tag and then stops. Building the evaluation population is S7's
    work. The dry run exercises every other part of the pipeline.
  - The manifest's cell-predictor reading for S7 (`s7_use`) is recorded as a recommendation for the
    reviewer to confirm before the tag (§9.7).
- 2026-11-30 (checkpoint 2 review ruling on the cell predictor, before the manifest fix):
  - **Problem.** The S2.5 frozen predictor knows only the headline's three cells
    (`code_completion|cruxeval`, `code_completion|he_completion`, `multi_language|hex_python`).
    S7 also scores the `sensitivity` view and the all-eligible view (R10's "all-tasks" view), and
    E1 runs on all three populations. Applying the frozen predictor there would put every
    non-headline task in a headline cell, which S4's P2 rejected. Code could not follow §9.7's
    free-text `s7_use` field without interpreting it.
  - **Ruling.** The manifest's `cell_predictor` gains a structured per-population field,
    `by_population`, which replaces `s7_use`. It names each population S7 scores by its code name
    (`headline`, `sensitivity`, `all_eligible`), with its R10 label and its uses:
    - where every family of the scored population is among the predictor's cells (the headline:
      the gate, E1 on the headline, E2, E3 and C2), v1 and every predicted-cell comparator read the
      frozen S2.5 predictor;
    - everywhere else (`sensitivity`, `all_eligible`, and E1 on those populations), v1 and the
      comparators all refit the predictor per training fold (P2 (a)), labelled as such.
  - Each population's mode is derived from the predictor's cells and the population's cells, not
    written by hand.
  - CLAIMS §1.1 and O3 govern the S0.3(c) comparator on the headline, so this is a spec ruling, not
    a CLAIMS amendment.
  - **Mechanics.** `Context.cell_predictor` holds a fitted predictor. When it is set,
    `cells.fit_predictor` returns it and fits nothing. The S7 entry point rebuilds the frozen
    predictor, checks its fingerprint against the manifest and refuses a mismatch before any fit.
    It puts the predictor on the context only for populations whose mode is `frozen`. The
    development dry run keeps refitting per training set, because its scored population is the
    predictor's training set.
  - A mechanics test, built through `s7_run`'s candidate building on development tasks, checks
    which predictor each policy reads under the field and that a changed fingerprint is refused.
    It reports no figures, because the frozen predictor was trained on those tasks.
