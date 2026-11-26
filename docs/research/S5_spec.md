# S5 spec: offline test of the router (pre-registration)

_Written 2026-11-26 on branch `s5-offline` (from `main` at `9de825a`), before any S5 code or
number. Status: **draft; every open point awaits the reviewer's and the user's ruling.** Each
section is committed before the code it governs. A change after a ruling needs a dated entry in
the change log (last section) giving the reason._

Sources read: plan §1 (C1, C2, DP2), §2, §4 S3–S5, §6; CLAIMS S0.1, S0.2, S0.3, S0.5 with A5,
S0.6–S0.8, S0.11, S0.13, §3–§6, O1, O8, O9, O13, O19, A1–A5; `docs/research/S4_spec.md` (P1–P12,
§4.2, §6, change log), `S4_versions.md`, `S3_analysis_spec.md`, `S3_results.md`; `router/core/`,
`router/baselines/`, `router/sim/`, `router/experiments/s4_v1.py`, `s4_v2.py`.

Open points list their options and a recommendation (**rec.**). Rules already in force are
marked **(fixed)** with their source.

---

## 1. Noisy-verifier handling (the unbuilt S4.2 item)

Plan §2 item 3 says "verifier outcomes are treated as noisy evidence", and S4.2 lists
"noisy-verifier handling". S4 did not build it: v2's per-group Beta (`core/stopping.py`) and the
new model's Laplace posterior (`core/ability.NewModelPosterior`) both treat a verifier PASS or FAIL
as the true outcome. This section fixes how both updates read a verdict as noisy evidence.

### 1.1 Scope

In scope: every place where a verifier verdict updates a posterior on the new model M.
- v2: `GroupPosterior.update` on calibration probes in the `verifier` pairing, on exploration
  calls, and on verified plan calls to M (none occur in the development runs, S4 spec §4.2, but the
  path exists and is tested).
- v3: `NewModelPosterior.update` (built now, used from checkpoint 2).

Out of scope, unchanged:
- The rescue classifier (S4.5). It is trained on the observable histories (PASS, FAIL, UNKNOWN,
  including false rejections; S0.13), so verifier error is already inside its training data.
- The cascade's stop on PASS and escalate on FAIL. That is a decision rule on the verdict, not an
  inference from it; its cost and acceptance under real verdicts are what replay measures.
- k-matched DimensionBest and every other R2 baseline. Their label rules are fixed by S2 and A5
  (PASS 1, FAIL 0, UNKNOWN dropped). They stay as defined, since a baseline that is changed when the
  router changes is no longer a fixed comparator.
- How known models' parameters move in-stream (plan §2 item 6). That belongs to the v3 assembly
  (§2, open point).

### 1.2 Fixed by rules in force

- **Error rates come from the known models on the training folds only (fixed: brief; S0.5, S0.6).**
  The new model's own rates are unknown when it arrives. M's training cells, and every scored
  task's cells, are absent from the rate fit (a test garbles both and checks that the rates do not
  move).
- **Ground-truth probes stay exact (fixed: S0.13, A5).** In the `gt_probes` pairing a probe's
  label is the S0.1 truth and updates the posterior as now.
- **UNKNOWN is never a label (fixed: S0.13).** It updates nothing, as now.
- **The k = 0 equivalence holds (fixed: R11; S4 spec §4.1).** With no call to M, v2 equals v1
  without M; the noise model changes only how an outcome moves the posterior.
- **Zero error rates reproduce the current update exactly** (a test, bit for bit for v2 and to
  10⁻¹² for the Laplace posterior). It follows that `router_v2` as run in S4 is the special case
  with both rates set to 0.

### 1.3 The noise model (open point N1)

Write f = P(PASS | the output fails) (false pass) and r = P(FAIL | the output passes) (false
reject), both on cells where the verifier ran (visible tests exist, S0.11). For an output that
passes with probability p:

    P(PASS) = (1 − r) p + f (1 − p),        P(FAIL) = r p + (1 − f)(1 − p).

- **(a) Two rates per group, the same for every model and task in the group (rec.).** It is the
  model the brief names, it matches how S3.6 measures the verifier, and it needs no per-model rate
  (which M cannot have).
- (b) One symmetric rate (f = r). S3.6 shows the two rates differ by an order of magnitude or more
  in most families (below), so (b) misstates both.
- (c) Rates that depend on the task's predicted difficulty. No measurement supports a form, and
  the headline's signal cells are too few to fit one (§1.4); this is E3's difficulty-linked noise
  as a sensitivity analysis, not the router's model.

Assumptions under (a), stated so they can be checked:
- Whether a cell has a signal is a property of the task (it has visible tests or not), not of the
  output, so UNKNOWN carries no information about the outcome and is ignored (S0.13).
- Verdicts on different tasks are independent given the outcomes. M gets at most one verdict per
  task, so the correlation between models' verdicts on the same visible tests does not enter M's
  likelihood.

**A verdict that carries no information.** When 1 − r − f ≤ 0, a PASS is no more likely on a
passing output than on a failing one, so the verdict cannot raise the posterior. The estimated
rates can reach this (DS-1000 in all-eligible: false reject 16 of 16; BigCodeBench-DS: false reject
0.83 and false pass 0.29, S3.6 complete case). Rec.: such a verdict **updates nothing** and is
counted as `uninformative`. The alternative, letting it update in the reversed direction, would
lower M's estimate on a PASS, and with rates fitted on a handful of cells the reversal is more
likely an estimation artefact than a property of the verifier.

### 1.4 Where the rates are estimated (open points N2, N3)

**Counts.** For a training group g (the training tasks' true S1.1 family, the label space the
router's group predictor outputs; as v1, P3 (a)), over the cells (training task in g, known model)
where the verifier ran:
- n_s(g) successes (S0.1) and x_r(g) of them with verdict FAIL;
- n_f(g) failures and x_f(g) of them with verdict PASS.

Pooled rates: R = Σ_g x_r / Σ_g n_s and F = Σ_g x_f / Σ_g n_f.

**N2, the level.**
- (a) Pooled: every group uses (F, R).
- (b) Per group, raw: f_g = x_f / n_f, r_g = x_r / n_s; a group with no signal cell uses the pooled
  rate.
- **(c) Per group, shrunk toward the pooled rate (rec.).** Beta-binomial partial pooling, as v1's
  P4 (a), one strength per rate:
  f_g = (x_f + κ_f F) / (n_f + κ_f) and r_g = (x_r + κ_r R) / (n_s + κ_r), with κ_f and κ_r from the
  ANOVA estimator of the intra-class correlation (`core.lookup.anova_rho` with one column, then
  `kappa_from_rho`) over the groups with signal cells. ρ ≤ 0 or undefined gives κ = ∞ (every group
  pooled); ρ ≥ 1 gives κ = 0 (raw).
- (d) Per model: not allowed for M, whose rates are unknown at arrival. Pooling the known models'
  per-model rates is (a) or (c).

Why (c): the rates differ by family far more than sampling noise. All-eligible complete case
(S3.6, whole view; quoted as the reason, never used as the rates):

| Family | False pass | False reject |
|---|---|---|
| lcb | 2 / 261 | 3 / 1,299 |
| humaneval | 1 / 5 | 3 / 339 |
| hex_python | 3 / 15 | 8 / 569 |
| he_completion | 0 / 42 | 18 / 302 |
| bcb | 44 / 417 | 767 / 1,167 |
| bcb_completion | 2 / 55 | 117 / 137 |
| ds1000 | 0 / 64 | 16 / 16 |

A pooled rate (the plan's 15% / 27% over 8,420 cells) misstates almost every family. Raw rates
(b) are unstable where a family has few signal failures. Development training folds, seed 0,
fold 0, counted over all 8 models (the router's fit uses the 7 known ones):

| Population | Group | n_s / x_r | n_f / x_f |
|---|---|---|---|
| headline | he_completion | 70 / 0 | 10 / 0 |
| headline | hex_python | 133 / 1 | 3 / 0 |
| headline | cruxeval | 0 / 0 | 0 / 0 |
| all-eligible | bcb | 183 / 131 | 49 / 10 |
| all-eligible | lcb | 216 / 1 | 32 / 0 |
| all-eligible | humaneval | 87 / 0 | 1 / 1 |

Over every fold of seed 0 the headline groups have at most 10 signal failures and 0 false passes,
so f is pinned only by shrinkage there.

**Degenerate cases.**
- A group with no signal cell (CRUXEval, MBPP completion, DS-1000 on the development folds) takes
  the pooled rates. Its own tasks give no verdict, but a task predicted into it may (a
  misprediction), and that verdict uses the pooled rates.
- No signal cell in the whole training pool: the rates are undefined and every verdict updates
  nothing (counted). This does not occur in the three development populations.
- A predicted group with no training row (or no text): the task is routed by the pool row and
  never explored (S4 spec §4.1), so no rate is needed.

**N3, the training pool for the rates.**
- **(a) The scored population's own training folds, with the 7 known models (rec.).** It is the
  pool every other part of v1 and v2 is fitted on (P2 (a)).
- (b) The full development pool's training folds (O1 lets the router learn from more). It adds
  cells only for families outside the population, which move the pooled rate and κ but not a
  group's own counts.

### 1.5 v2's update: the posterior per (M, group) (open point N4)

The Beta prior Beta(α₀, β₀) of S4 spec §4.1 (P8 (a)) is unchanged. Each exact outcome (a
ground-truth probe, or a verdict when f = r = 0) multiplies the posterior by p or (1 − p). Each noisy
verdict multiplies it by the affine likelihood of §1.3, which is not conjugate.

- **(a) The exact posterior as a mixture of Betas (rec.).** With a exact PASSes, b exact FAILs and n
  noisy verdicts, the product of the n affine factors expands to Σ_j c_j p^j (1 − p)^(n−j), so the
  posterior is

      Σ_{j=0..n} w_j · Beta(α₀ + a + j, β₀ + b + n − j),   w_j ∝ c_j · B(α₀ + a + j, β₀ + b + n − j),

  where j counts the latent true passes among the noisy outcomes. A noisy PASS with rates (f, r)
  maps the coefficients c_j to c'_{j+1} += (1 − r) c_j and c'_j += f c_j; a noisy FAIL maps them to
  c'_{j+1} += r c_j and c'_j += (1 − f) c_j. Coefficients and weights are kept in log space. A
  group sees at most 5 probes plus its exploration calls, so n stays small (at most 9 in the S4
  runs, S4 spec §4.2).
  - Mean: Σ_j w_j (α₀ + a + j) / (α₀ + β₀ + a + b + n).
  - Logit SD, which the stopping rule reads: with α_j, β_j the component parameters and
    m_j = ψ(α_j) − ψ(β_j) (the mean of logit p under Beta(α_j, β_j)),
    Var[logit p] = Σ_j w_j (ψ₁(α_j) + ψ₁(β_j)) + Σ_j w_j (m_j − m̄)², with m̄ = Σ_j w_j m_j.
    With no noisy verdict (one component) the SD is computed exactly as now.
  - Reported α and β: the expected counts α₀ + a + E[j] and β₀ + b + n − E[j], which equal the
    current α and β when there is no noisy verdict.
  - Hand example (a unit test): prior Beta(1, 1), one noisy PASS with f = 0.1, r = 0.2. The
    weights are 0.4 / 0.45 = 0.889 on Beta(2, 1) and 0.05 / 0.45 = 0.111 on Beta(1, 2); the mean
    is 0.6296, which equals ∫ p (0.1 + 0.7 p) dp / ∫ (0.1 + 0.7 p) dp.
- (b) A grid posterior on p (for example 2,001 points). Exact up to the grid, but the logit SD
  needs care near 0 and 1 and the zero-rate case no longer reproduces the Beta numbers exactly.
- (c) Moment matching (assumed-density filtering): after each noisy verdict, replace the posterior
  by the Beta with the same mean and variance. Close to (a) for one verdict; the error compounds
  over several, and the stopping rule reads the logit SD, which (c) does not match.
- (d) Soft counts: add P(true pass | verdict) to α and its complement to β. Simple, but it treats
  a noisy verdict as a fraction of an exact one, so it overstates the evidence and stops early.

**What the stopping rule and the menu read.** The stopping rule reads the logit SD of (a)
(≤ `STOP_POSTERIOR_SD`, unchanged). M enters the group's menu at the posterior mean (P9 (b),
unchanged), and a group out of budget at the pool prior μ_g (unchanged).

### 1.6 The new model's Laplace posterior (`ability.NewModelPosterior`) (open point N5)

The posterior over (δ, γ_1, …, γ_G) has the Gaussian prior of S4 spec §6.1. An exact outcome adds the
logistic log-likelihood, as now. A noisy verdict on a task with linear predictor
η = μ_g + δ + γ_g − b_q adds log q or log(1 − q) with q = f + (1 − r − f) σ(η).

- **(a) Fisher scoring to the MAP, covariance from the expected information (rec.).** With
  a = 1 − r − f and s = σ(η)(1 − σ(η)), a noisy verdict y contributes the score
  (y − q) · a s / (q (1 − q)) and the expected information (a s)² / (q (1 − q)) to the coefficients it
  loads on. The step is the same damped step as now. The covariance is the inverse of the summed
  expected information plus the prior precision, which is always positive definite. With f = r = 0,
  q = σ(η), the score is (y − σ) and the information is s: the current Newton iteration, which a test
  checks to 10⁻¹².
- (b) Newton on the observed Hessian of the noisy likelihood. log(f + a σ(η)) is not concave (it is
  convex in the left tail when f > 0), so the observed Hessian can fail to be positive definite
  and the current damped Newton, which assumes concavity, can step the wrong way.
- (c) EM with the latent true outcome as a fractional label, then the Laplace covariance of the
  last M-step. It reaches the same MAP as (a), but the complete-data information overstates the
  precision, so the offset SD comes out too small and the stopping rule fires early.

The offset SD the stopping rule reads (√Var(δ + γ_g), S4 spec §6.1) comes from (a)'s covariance.
Which observations reach this posterior, and whether known models' parameters move, is set by the
v3 assembly (§2).

### 1.7 Which rates each observation uses

| Observation | Task | Group whose rates apply | Pairing `gt_probes` | Pairing `verifier` |
|---|---|---|---|---|
| Calibration probe | training task | its true family (the group it was drawn for) | exact (ground truth) | noisy |
| Exploration call | scored task | its predicted group | noisy | noisy |
| Verified plan call to M | scored task | its predicted group | noisy | noisy |

UNKNOWN updates nothing in every row. An unverified plan call returns no verdict (S4 spec §4.2).

### 1.8 Versions, run and report

- **`router_v2_exact_verdicts`**: S4's `router_v2` (P9 (b)) under its S5 name. It is not rerun
  for S5 and its outputs (`out/s4_v2_*`) stay byte-identical. In code and in the S4 outputs it keeps
  the names `router_v2_gt_probes` and `router_v2_verifier`; the S5 name is used in
  `docs/research/S5_versions.md` only.
- **`router_v2_noisy`** (`router_v2_noisy_gt_probes`, `router_v2_noisy_verifier`): v2 with the
  §1.3–§1.5 rulings. In code, `RouterV2(..., noise="group_shrunk")` (or the ruled level); the
  default `noise="exact"` is the S4 router, unchanged.
- **Run** (`router/experiments/s5_v2_noise.py`): the S4 protocol of `s4_v2.py` (three populations
  under P1 (b), seeds 0–4, all 8 models left out in turn, both pairings, the same folds), with the
  comparators k = 0, k-matched DimensionBest at the noisy v2's k (A5 label mix), and k = ∞. The
  probes are drawn from the same stream (21, `s4_probe_draw`) with the same seeds, so the noisy and
  exact v2 get the same probes and folds; **no new stream id is needed for this step.** Outputs
  `out/s5_v2_noise_seeds.csv`, `s5_v2_noise_seed0.csv`, `s5_v2_noise_groups.csv`,
  `s5_v2_noise_rates.csv` and `s5_v2_noise.json`, byte-reproducible.
- **Reported, beside the exact-verdict v2 on the same rows:**
  - acceptance, cost, gaps and savings against k = 0, k-matched DimensionBest and k = ∞, break-even
    length and per-task saving (as S4);
  - a paired comparison of noisy against exact v2 per row (gap, saving), with paired
    cluster-bootstrap CIs on the gate seed;
  - the evidence per row: posterior updates from exact outcomes, from noisy verdicts, and verdicts
    that updated nothing because they were uninformative, so that a row with no difference can be
    told apart from a path never exercised;
  - stops (count, k at stop, stops the prior alone gives) against the exact v2;
  - the fitted rates per (population, seed, fold, held-out model, group): counts, raw and shrunk f
    and r, κ_f, κ_r.
- Versions log: both in `docs/research/S5_versions.md`, the exact one pointing to its S4 figures.

### 1.9 Tests

- The v2 mixture against the hand example of §1.5, and its mean and logit SD against numerical
  integration of the unnormalised posterior over p on a fine grid, for several verdict sequences
  (no random draw).
- Zero rates: the mixture's mean, SD, α and β equal the current exact update bit for bit on a
  verdict sequence; `RouterV2(noise=...)` with all rates forced to 0 gives `router_v2`'s decisions
  and outputs on a toy stream.
- Ground-truth probes are exact under any rates; UNKNOWN updates nothing; an uninformative verdict
  (1 − r − f ≤ 0) updates nothing and is counted.
- The rate fit: counts, pooled and shrunk rates on a hand example; κ = ∞ and κ = 0 cases; a group
  with no signal cell takes the pooled rate; it reads only the known models' training cells (M's
  training cells and the scored tasks' cells garbled, rates unchanged).
- The Laplace posterior: zero rates reproduce the current posterior to 10⁻¹²; a noisy PASS moves the
  offset less than an exact one and shrinks the SD less; the covariance stays positive definite;
  the MAP agrees with a one-dimensional numerical optimum for a single-group case.
- Every existing v2 test passes unchanged (the default is exact), and the S2 garbage tests and the
  one-sided shuffled-label check run on `router_v2_noisy` (headline, both pairings).
- S4.6: the rate fit fits no item parameter and is listed in `guards.NOT_ITEM_FITS` with that
  reason.
- Earlier outputs: `s2_*`, `s3_*` and `s4_*` rerun byte-identical after the code change.

---

## Change log

- 2026-11-26: §1 written before any S5 code.
