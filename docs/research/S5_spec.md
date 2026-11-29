# S5 spec: offline test of the router (pre-registration)

_Written 2026-11-26 on branch `s5-offline` (from `main` at `9de825a`), before any S5 code or
number. Status: **ruled 2026-11-26** (reviewer check of checkpoint 1, approved by the user; the
rulings are listed in the change log and in §11). Each section is committed before the code it
governs. A change after a ruling needs a dated entry in the change log (last section) giving the
reason. §12 pins the checkpoint 2 implementation details, committed before their code._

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

**N6, the small-count rule (ruled 2026-11-26: (d) with one change; level `group_shrunk_n6`).**
The level as built (`group_shrunk`, run as `router_v2_noisy`) stays unchanged and logged. The N6
level computes, from the same counts:
- Pooled Jeffreys rates: F = (Σ_g x_f + ½) / (Σ_g n_f + 1) and R = (Σ_g x_r + ½) / (Σ_g n_s + 1).
- κ_f and κ_r from the ANOVA estimator on the raw counts, exactly as built, then floored:
  κ = max(κ, 10). κ = ∞ stays ∞ (every group pooled).
- Per group with signal cells of a kind: f_g = (x_f + ½ + κ_f F) / (n_f + 1 + κ_f) and
  r_g = (x_r + ½ + κ_r R) / (n_s + 1 + κ_r), the group's Jeffreys rate shrunk toward the pooled
  Jeffreys rate. A group with n_f = 0 (or n_s = 0) takes F (or R) exactly; so does a group not seen
  in training.
- **Undefined rates.** When the training pool has no signal cell of one kind (Σ n_f = 0 or
  Σ n_s = 0), the missing rate is undefined (neither 0 nor the Jeffreys ½), and since both
  verdicts' likelihoods depend on both rates, **every** rate of that fit is undefined: every PASS and
  FAIL in that fit updates nothing and is counted as `rate_undefined`, separately from
  `uninformative` (1 − r − f ≤ 0). This replaces the "missing rate is 0" rule for the N6 level only.
- Ground-truth probes stay exact; UNKNOWN updates nothing; the k = 0 equivalence holds (fixed rules
  of §1.2, unchanged).
- Check against the change log's figures: on `sensitivity`, HumanEval's f in its fits with
  x_f = n_f = 1 is 0.148–0.203 under (d) (a test recomputes one fit by hand).
- Versions: `router_v2_noisy_n6_gt_probes` and `router_v2_noisy_n6_verifier`
  (`RouterV2(..., noise="group_shrunk_n6")`). v3 uses this level (ruling). N6 does not enter DP2 as
  ruled: in arm A1 with `gt_probes` every outcome is an exact probe.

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
  (Done 2026-11-26: `s4_v1` and `s4_v2` reran byte-identical; `s2_*` and `s3_*` were not rerun,
  because no module they import changed: the change touches `router/core/*` and `s4_v2.py` only,
  and no S2 or S3 script imports either.)

---

## 2. Router v3: v2 with the hierarchical ability model (governs checkpoint 2)

**Fixed:** plan §2 build order ("v3: v2 plus the hierarchical ability model, kept only if DP2 says
yes"); S0.13 (`STOP_POSTERIOR_SD` is stated for the offset's posterior SD; probes, exploration and
the cap as in v2); R11 (k = 0 is the pool prior); S4 rulings P2 (a), P3 (a), P7 (a), P9 (b), P10,
P12; §1 of this spec for the evidence.

**Fitted per fold (training folds only, the known models without M):**
- `ability.fit(kind="hier")` on the known models × the training tasks, groups = the training tasks'
  true S1.1 families (as v1, P3 (a)), with the S4.6 guard;
- `difficulty.fit` on the training tasks' fitted b and their `content_text` (pinned MiniLM, S4.4),
  with the guard; a scored task's b̂_q comes only from this predictor (S4.6);
- v1's table without M (`RouterV1().fit_parts`), the menu and the cascade, unchanged;
- the verifier rates of §1.4 (the ruled level).

**M's posterior.** `NewModelPosterior` over (δ, γ_1, …, γ_G) (S4 spec §6.1). Evidence, all
through §1:
- a calibration probe: its training task's group and fitted b_q;
- an exploration call or a verified plan call: the scored task's predicted group and b̂_q.

**What the router decides on (open point V1).** v1's menu holds per-group shrunk acceptances for the
known models. M must enter it on a comparable scale.
- **(a) Per group, M's mean acceptance over the group's training tasks (rec.):**
  â_g(M) = mean over training tasks q in g of σ(μ_g + δ̂ + γ̂_g − b_q), with b_q the fitted training
  difficulties. M enters the group's menu at â_g(M) with its probe cost (S4 spec §4.2), exactly where
  v2 enters the Beta mean. Against v2 it changes one thing, the estimate: pooled across groups
  through δ and shrunk toward the pool through σ_γ. b̂_q is used only for evidence on scored tasks.
- (b) Per task for M only: σ(μ_g + δ̂ + γ̂_g − b̂_q) against the known models' per-group means. It
  compares a task-level estimate with group averages, so on tasks predicted easy M is favoured for
  a reason that holds for every model.
- (c) Per task for every model: each known model's P(pass) from its fitted (δ_m, γ_m,g) and b̂_q,
  M's from its posterior, Rule A per task with the group's mean costs. This replaces the lookup
  table by the ability model for every model (the reading "the routing model is the hierarchical
  model" of DP2's consequence). It is a larger change than "v2 plus", logged as its own version
  `router_v3_per_task` if ruled in.
- Plug-in or posterior-averaged P(pass): **plug-in** at the posterior mean, as v2 enters the Beta
  mean (rec.); the posterior-averaged value (probit approximation σ(m / √(1 + π v / 8))) as a logged
  variant.

**Stopping (fixed by S0.13, one open detail).** A group stops exploring when the offset SD
√Var(δ + γ_g) ≤ 0.5 under the Laplace covariance. With no evidence the SD is √(σ_δ² + σ_γ²) from the
fit; where that is already ≤ 0.5 every group stops at k = 0 (prior-driven, reported as in S4).
Since δ is shared, one group's evidence lowers every group's SD, so the rule is checked for every
group after every update (rec.), not only for the group that got the outcome.

**Known models in-stream (open point V2).** Plan §2 item 6: "each verified outcome updates the
model's posterior".
- **(a) Only M's posterior moves; the known models' parameters stay at their training fit (rec.).**
  Their parameters come from every training task, an in-stream refit per verdict is a different
  method (online IRT) that the plan does not describe, and on the headline 88.9% of tasks give no
  verifier signal (S3.6).
- (b) Known models also get a Laplace update of (δ_m, γ_m) from their verified in-stream outcomes, b
  fixed; its own logged version if ruled in.

**The k = 0 equivalence (fixed).** With no call to M there is no probe cost, M is never entered,
and v3 equals v1 without M (tested, as v2).

**Version names.** `router_v3_gt_probes` and `router_v3_verifier` (with §1's noise level as ruled),
plus any ruled variant.

---

## 3. Router v4: the stop-or-escalate classifier and the cheap-first policy (governs checkpoint 2)

**Fixed:** plan §2 item 5; S4.5 (`core/rescue.py`, `policy.break_even_ratio`, `cheap_first_ladder`,
`within_budget`); P11 (L = 2.0); P12 (no budget cap by default); S0.13 (rescue decisions trained on
observable histories); O19 (C2's bar: per-cell Rule A, no-signal cells escalated).

**The base (open point V3).** Plan: "v4: v3 (or v2) plus the stop-or-escalate classifier". In E2 no
model is new, and v2 and v3 then reduce to v1 (no probes, no exploration, the same table).
- **(a) v4 = v1's table and fixed parts plus the policy below; in an E1 run the onboarding layer is
  the base's, v2 or v3 as DP2 rules (rec.).** E2 runs v4 with all eight models known.
- (b) Build v4 on both v2 and v3 and log both; in E2 they are the same run.

**The ladder per group (open point V4).**
- **(a) Target = the group's best direct model by shrunk acceptance (P0.6's CellBest column on v1's
  shrunk table); cheaper rungs go in front by `cheap_first_ladder` (rec.).** The ladder is then the
  cheap-first route to the best model's acceptance, which the rescue classifier truncates.
- (b) Target = v1's chosen candidate (already cost-aware through the margin). Where v1 picks a cheap
  direct model, no rung is cheaper and v4 equals v1 there.
- Inputs of `cheap_first_ladder`, all from the training folds: c_i = the group's mean released cost
  of model i plus `VERIFIER_RUN_USD` × the group's verifier-run share for i; q_i = the shrunk (as
  v1, P4 (a)) group frequency of a PASS verdict for model i, plus UNKNOWN in accept mode (S4.5: q is
  the probability the ladder stops at the rung, not P(success)).
- Under escalate, a group with no verifier signal has q = 0 for every cheaper model, so its ladder
  is the target alone and the rescue classifier has no decision point there (S4 spec §6.3).

**Truncation.** After a rung that does not end the task (FAIL, or UNKNOWN under escalate), give up
when the calibrated P(a later rung passes | history) < t; t is fitted on the training folds'
out-of-fold predictions for acceptance loss ≤ L = 2.0 points (P11). Modes: escalate (`router_v4`,
C2's mode) and accept (`router_v4_accept`, logged).

**Budget cap.** None by default (P12). If a run sets one, the end-of-task rule is S4 spec §6.3's:
when the cap blocks the next rung, accept the last output in accept mode, give up in escalate mode.

**A gap to record (open point V5).** On an UNKNOWN verdict the router has three actions: accept the
current output, escalate, or give up. S4.5 built escalate against give up only. S3.2 found that the
oracle-on-no-signal bound's saving over Rule A escalated (+52.5 points) comes from **accepting** a
cheaper rung's output on no-signal cells when it is correct. v4 as planned cannot take that action,
except through accept mode for a whole ladder.
- **(a) v4 as planned, C2's definition (a give-up classifier) (rec. for checkpoint 2).**
- (b) Add in S5.5 an accept-on-UNKNOWN classifier, P(the current rung succeeds | UNKNOWN, history,
  text), with its own threshold for loss ≤ L, as a separately logged version. It is a new component
  (spec and unit tests first), not part of C2 as defined.

---

## 4. S5.1: evaluation of the ability model (governs checkpoint 2)

**Fixed:** plan S5.1 (leave-one-model-out held-out log-likelihood; k = 0 scored at the pool prior;
rankings per single draw; DP2 decided in routing units, not here); R8, R11, R12; S4.6.

**Protocol.**
- Populations: the headline, sensitivity and all-eligible development splits as in S4 (P1 (b));
  seeds 0–4; `stats.dev_folds`.
- For each held-out model M and fold: fit on the known models × the training tasks; predict M's
  S0.1 outcomes on the scored fold's tasks, whose difficulties are predicted by `difficulty` (b̂_q;
  never fitted on them, S4.6).
- k ∈ {0} ∪ `DP2_K_GRID`. At k = 0, M is at the pool prior (δ = mean known δ, γ = 0; R11). At k > 0,
  M's posterior after k calibration probes drawn uniformly without replacement from the training
  tasks where M is available (stream 31, `s5_s51_probes`), labelled by the ground truth; a
  verifier-label variant is reported beside it.
- **Score:** mean held-out log-likelihood per task (nats) and the Brier score, per held-out model,
  never pooled (R8), with paired cluster-bootstrap CIs over problems on the gate seed.
- **Predictive (open point S1):** (a) the posterior predictive, probit-approximated
  σ(m / √(1 + π v / 8)) (rec.: the log-likelihood penalises over-confidence, which is what the
  stopping rule relies on); (b) the plug-in σ(m), reported beside it either way.

**Comparison models (each with the same k probes):**
- the 1PL (`irt.fit`; P = σ(θ_M − b_q); M's θ from the probes, with the known models' θ distribution
  as the prior; never θ = 0);
- the hierarchical model (S4.3);
- the shrunk lookup table as a probability model: M's per-group Beta posterior of v2 (prior from
  the known models' spread, P8 (a)), predicting its posterior mean for every task of the group;
- the pool base rate (one constant per group: the known models' mean acceptance), as a floor.

**Rankings per single draw (R12).** For each seed and k: the Spearman correlation between the
eight models' δ estimated from their k probes (each model held out in turn) and their δ from the full
training fit, reported per draw with the spread across draws beside it, never averaged into a
verdict.

**σ_γ's measured low recovery (S4.3: about 9% low on simulated data; open point S2).**
- **(a) Report the fitted σ_γ per fold, plus a simulation at the fitted values (stream 36,
  `s5_s51_sim`): the recovery of σ_γ and the coverage of the offset's 90% Laplace interval (rec.).**
  The coverage shows whether the low σ_γ makes the SD the stopping rule reads too small.
- (b) Inflate σ_γ by the simulated factor: a correction tuned on simulation, not recommended without
  (a)'s coverage result.

---

## 5. E1 (S5.2): onboarding arms (governs checkpoint 2)

**Fixed:** S0.5 with A5 (k counts every call to M; the pairings `gt_probes` and `verifier`; every arm
with the same k, the comparator included, gets the same outcomes from the same label source); S0.13
(probe and exploration rules; UNKNOWN never a label); `DP2_K_GRID` = {10, 25, 50, 100}; replay only;
leave-one-model-out, per model, never pooled (R8); seeds 0–4, gate seed 0.

**Arms (each run with the v2 posterior and with the v3 posterior, on the same probes):**
- **A0, zero-probe prior.** No call to M. A router cannot enter M into a cost-aware menu without any
  cost information, so A0 is v1 without M, the k = 0 comparator (rec.). The alternative, M at the
  pool prior with a cost estimated from its published price and token counts, needs per-task token
  counts the router does not have at decision time.
- **A1, k random probes.** k calibration probes drawn uniformly without replacement from the
  training tasks where M is available (stream 32, `s5_e1_random`); no exploration; M enters every
  group's menu at its posterior after the probes.
- **A2, k stratified probes.** Strata = (training group, difficulty band), the bands being terciles
  of the fitted training b within the group. k is split over groups as evenly as possible (groups in
  sorted order take the remainder first), and within a group over its bands the same way; draws
  within a stratum come from stream 33 (`s5_e1_stratified`). A stratum with too few tasks passes its
  share to the next stratum of its group, then to the next group.
- **A3, in-stream learning with stopping.** v2 or v3 as built (probes ≤ 5 per group, every tenth
  request explored, the stopping rule, the call cap). Its k is realised, not set (§9, O2).

**Comparator.** k-matched DimensionBest at the arm's k (`lookup.KMatchedDimensionBest`; given more
information: it reads the dimension).
- **Which outcomes it gets (open point E1).** S0.5 says "exactly the same k outcomes".
  - **(a) For A1 and A2, the arm's own probe tasks and labels (rec.).** S0.5 read literally. It needs
    one new option on the comparator (a given probe set); S2's draw-based modes stay unchanged.
  - (b) Its own draw from stream `probe_draw`, as in S2–S4: the same k and label source, different
    tasks.
  - For A3 the router's live outcomes are on scored tasks, which a lookup table built from training
    tasks cannot take, so A5's mix stays (the same counts and sources, its own draw).
- **Pairings.** In A1 and A2 every outcome is a probe, so `gt_probes` labels all k by the ground
  truth and `verifier` labels them by the verifier (UNKNOWN counts in k and is never a label).

**Ruled 2026-11-26:** E1 (a), the arm's own probes, for A1 and A2.

**Single pass, no repeated problem (S0.5; fixed, not an open point).** S4 scored every task of the
scored fold, so a problem with several variant tasks appears more than once in a stream (headline
development: 195 tasks, 180 problems). S0.5 requires a single pass with no repeated problem (R13
problem id) and a test, so scoring every task is not allowed in E1. **One task per problem in each
E1 stream, the variant drawn per seed from stream 34 (`s5_e1_variant`)**; in-stream learning then
cannot learn a problem from its own variant. A test checks that no problem id repeats. (The former
option (b), every task as in S4, was withdrawn by the ruling.)

**Reported** per (population, held-out model, pairing, arm, posterior, k): acceptance, cost (probe
cost spread over the scored tasks, S0.2), the gap and saving against k-matched DimensionBest and
against k = 0, paired cluster-bootstrap CIs on the gate seed, the break-even length; for A3, the
distribution of probes and exploration calls the stopping rule used, per group and per fold, and
each group's end state. Populations: the headline, sensitivity and all-eligible development splits.
**Every E1 row also reports v3 against v2 on the same arm and probes, paired** (gap, saving, the
number of tasks whose decision differs; ruling with A7), beside v3 and v2 against k-matched
DimensionBest. The v2 posterior in E1 uses the N6 rates (§1.4), as v3 does, so the two differ only
in the model. Implementation pins: §12.3.

---

## 6. DP2's decision rule (ruled 2026-11-26: option (ii), CLAIMS A7)

CLAIMS §3 as amended by A7: "Does the hierarchical model beat k-matched DimensionBest in routing
units (AvgPerf, cost) at a k in {10, 25, 50, 100}, on the development split, **and does it beat the
shrunk lookup table (router v2) on the same arm and the same probes**?" On "no", the routing model
is the shrunk lookup table and IRT is reported as an ablation. The rule below was ruled before any
DP2 number was computed; the evaluator (`router/experiments/s5_dp2.py`) and its unit test on toy
numbers are committed before the first E1 run.

**The rule.**

| # | Item | Ruling |
|---|---|---|
| D1 | Point estimate or CI | Gate-seed point estimates. CIs (paired cluster bootstrap over problems, **2,000 resamples**, `N_BOOT_GATE`, since these numbers decide a DP) and S0.8's "at the threshold" labels are reported beside; neither changes the verdict |
| D2 | "Beats" k-matched DimensionBest (condition (i)) | S0.3(c)'s shape: saving > 0 and gap ≥ −2 points. Both sides carry the same k probes' cost |
| A7 | "Beats" v2 (condition (ii)) | On the same arm and probes: gap ≥ 0 and saving ≥ 0, at least one of them strictly. A held-out model on which v3 and v2 make the same decision on every scored task counts as not beating |
| D3 | Arm and posterior | A1 (k random probes) with the v3 posterior; v2 is A1 with the v2 posterior on the same probes |
| D4 | Population | The headline development split (one task per problem, §5) |
| D5 | Pairing | `gt_probes` (in A1 all k probes are labelled by the ground truth) |
| D6 | Eight held-out models into one verdict (never pooled, R8) | At least 5 of the 8 |
| D7 | "At a k" | At any one k of the grid; the result at every k is reported, and the report states the four looks as a multiplicity |
| D8 | A k a population cannot reach | "Not reached", never extrapolated, and not one of D7's looks; if no k is reachable, DP2 is "not reached". A k is reached when every fold of the gate seed has at least k training tasks where the held-out model is available |
| D9 | Seeds | Gate seed 0 decides; seeds 1–4 reported beside it |

**How the conditions combine (our reading, committed before any number; flagged for the
reviewer).** At a grid value k, a held-out model M **counts** when it meets condition (i) **and**
condition (ii) at that k. DP2 holds at k when at least 5 of the 8 held-out models count at k (the
same models meeting both). DP2 is **yes** when it holds at one or more reached k, **no** when it holds
at none, and **not reached** when no k is reached. The other reading (5 of 8 on each condition
separately, possibly different models) is reported beside the verdict, labelled as not the rule.

**Arithmetic.**
- Gap = v3's acceptance minus the comparator's (points, S0.1), on the same scored tasks; saving =
  100 × (comparator cost − v3 cost) / comparator cost, costs including the probes (S0.2).
- "Strictly" and "≥" use a tolerance of 10⁻⁹ (points and percent): gap ≥ 0 means gap ≥ −10⁻⁹, and
  strictly positive means above 10⁻⁹. It only absorbs floating-point noise in sums of equal costs.
- "Same decision on every scored task": the replay records of v3 and v2 agree on the action, the
  final model and the number of calls for every scored task of every fold (as checkpoint 1's
  `n_tasks_decision_differs_from_exact`).
- "At the threshold" (S0.8, a reporting label only), per model and condition: the gate-seed estimate
  clears its threshold but falls to it or below on another seed, or its CI lower bound is at or below
  it, or its margin is under 0.1 (`AT_THRESHOLD_MARGIN`). Thresholds: saving 0 and gap −2 for (i);
  gap 0 and saving 0 for (ii) (labelled on the quantity that is strictly positive, both when both
  are).

**Reported beside the verdict** (none of it changes the verdict): every k, every model, both
conditions, the counts per k for (i) alone, (ii) alone and jointly; A2 with v3; A1 and A2 with the
v2 posterior against k-matched DimensionBest; the `verifier` pairing; the `sensitivity` and
all-eligible populations; seeds 1–4; A3 (labelled by its cap, at its realised k, never a DP2 look;
§9 O2).

---

## 7. E2 (S5.3): cost at matched acceptance (governs checkpoint 3)

**Fixed:** S0.11 (the headline set, the real X13 verifier); O2 (complete case); R2 (every baseline);
R3 (CPAT with an acceptance floor); R4 (exec-scored tasks only; the headline set is all
exec-scored); O13 and S0.2 (price sweep ×0.5 / ×2, one model at a time; verifier-cost sweep ×1 /
×10 / ×100); O19 (C2's bar); the S4 deferral (cost at matched acceptance traced over m, each m a
logged version).

**Population and models.** The headline development split (195 tasks, 180 problems), all eight
models known; with no new model v2 and v3 equal v1 (§3). Seeds 0–4, gate seed 0, paired
cluster-bootstrap CIs (1,000 resamples; no DP is decided in E2).

**Routers:** `router_v1`, `router_v1_accept`, `router_v4`, `router_v4_accept` (§3).

**Baselines (R2, CLAIMS §6), by code name:** `dimension_best` (full), `dimension_best_cost_aware`,
`cellbest_pred` (the S0.3(c) comparator), `cellbest_true` (reference), `zero_loss_pred` and
`zero_loss_true`, `ruleA_*` and `ruleB_*` in both modes with predicted and true cells (C2's bar is
`ruleA_escalate_pred`), `fixed_cascade_accept` and `fixed_cascade_escalate`, `best_single`
(always-best), and `random`, `linucb` and `knn` as S2 reports them. k-matched DimensionBest belongs
to E1 (no model is new here).

**Released ACRouter (open point E3).** Its decisions cover 67 of the 195 headline development tasks
(ID-test tasks only; `s2_baselines.json`). Rec.: report it on those 67 tasks only, with every router
and baseline also scored and paired on the same 67, labelled as a subset, never in the 195-task
tables.

**Cost at matched acceptance (open point E4).**
- Traces: v1 and v1 accept over the margin m ∈ {0, 0.01, 0.02, 0.05, 0.10}; v4 and v4 accept over m
  (its table's margin) and over L ∈ {0.5, 1.0, 2.0, 4.0}. Each grid point is its own logged version
  (S0.7).
- Against a comparator with acceptance A: **(a) the cheapest traced point whose acceptance is ≥ A,
  with its paired CI against the comparator (rec.: no interpolation between policies that were not
  run)**; (b) linear interpolation of cost between the two traced points around A. If no traced
  point reaches A, the result is "not matched" and the closest point is reported.
- Comparators: the best single model, `cellbest_pred`, `ruleA_escalate_pred` (C2's bar),
  `dimension_best_cost_aware`, `fixed_cascade_escalate`.

**CPAT** with the floor at the best single model's acceptance (R3); "not defined" where a policy is
below it.

**Sweeps.** Price ×0.5 and ×2, one model at a time (16 runs per version), changed in fitting and in
scoring (a price change is a change of the world the router is fitted in); the range of each
reported number. Verifier cost ×1, ×10 and ×100 the same way.

**Sensitivity.** CRUXEval ≥ 0.8: decisions fitted under the main rule and scored under the lenient
one (as S4).

---

## 8. E3 (S5.4): simulated verifier noise (governs checkpoint 3)

**Fixed:** S0.11 and R1 (simulated noise is a sensitivity analysis only); `sim.verifier.NoiseVerifier`
(one uniform per cell drawn up front, so every router sees the same noise on the same cell); plan
S5.4 (ε ∈ {0, 0.1, 0.2, 0.3}; uniform, one-sided and difficulty-linked; reported against the
real-verifier result).

- **Noise types.** Uniform: false pass = false reject = ε. One-sided: false pass = ε, false reject =
  0, the direction that accepts wrong code (rec.); a false-reject-only variant is reported beside it.
  Difficulty-linked: per task ε_q = 2ε · ρ_q, with ρ_q ∈ (0, 1] the task's rank fraction by the eight
  models' mean failure rate (the simulator knows the truth; the router never sees ρ_q), so the mean
  over tasks is ε (clipped at 1).
- **Signal pattern (open point E5).** (a) Keep the real no-signal mask: cells without visible tests
  stay UNKNOWN (rec.: comparable with the real-verifier result); (b) every cell gives a simulated
  verdict, as a labelled variant.
- **Fitting.** Routers and baselines are fitted and scored under the same simulated verifier (the
  training verdicts are simulated too). Routers: v1 and v4, both modes; baselines:
  `ruleA_escalate_pred`, the fixed cascade in both modes, `best_single`.
- **Stream.** A new id, 35 (`s5_e3_noise`): one draw per seed shared by every ε and type (common
  random numbers: a cell flipped at ε = 0.1 is also flipped at 0.2). S2's `verifier_noise` (id 4)
  stays S2's.

---

## 9. Open points raised by the S4 review (for the reviewer and the user)

**O1. Probe limits against the k grid.** S0.13 caps calibration probes at 5 per group and 100 per
model. The headline, sensitivity and all-eligible development populations have 3, 6 and 13
families, so a probe arm under that cap reaches at most 15, 30 and 65 probes: A1 and A2 could not
reach k = 25, 50 or 100 on the headline, nor k = 100 anywhere. k-matched DimensionBest's own draw
(S2) has no per-group cap.
- (a) The cap applies to E1's probe arms, and the unreachable k are "not reached" (D8). On the
  headline only k = 10 is then reachable.
- **(b) E1's probe arms are an experiment design outside S0.13's router limits: k probes are drawn
  across groups without the per-group cap (A2 still spreads them over groups and bands), limited
  only by the available tasks (rec.).** S0.13's limits are the router's operating rule for a live
  onboarding, which A3 keeps; E1's grid measures the outcomes-to-decision curve, which the cap would
  cut off at 15 on the headline. This changes how S0.13 applies, so it is a **CLAIMS amendment**
  (proposed text in the Outcome).

**Ruled 2026-11-26: O1 (b), CLAIMS A6** (E1's fixed-k probe arms and S5.1's probe draws are
outside S0.13's per-group and per-model probe limits, limited by the available tasks; A3 keeps
them).

**O2. Reachability of in-stream k.** In S4, A3's realised k per fold averaged 18.2, 61.6 and 33.8
(headline, all-eligible, sensitivity), none on the grid.

**Ruled 2026-11-26 (restated; option (a) as first written was not approved).** Under A5, k counts
plan calls to M and the cap does not (S4: 609 plan calls in 42 rows), so a run with cap = k can
realise more than k. A3 is run once per grid value with the call cap set to that value; each run is
**labelled by its cap** (`cap10`, `cap25`, `cap50`, `cap100`) and reported, and matched to k-matched
DimensionBest, **at its realised k per fold** (as S4), never placed at the grid value. A3 is not one
of DP2's looks (D3). The text of options (a) and (b) below is kept as written.
- **(a) Run A3 once per grid value with the call cap set to that k (cap = probes + exploration, S4
  spec §4.2; plan calls still count toward k), and report A3 at its realised k beside the cap
  (rec.).** Each run then sits at or below a grid value, and the comparator is matched at the
  realised k per fold, as in S4. A cap that the stopping rule never reaches gives the same run at
  several grid values; that is reported, not hidden.
- (b) Run A3 once (cap 100) and place it at its realised k, with no grid point.

**O3. C1's "on both corpora".** CLAIMS §4 C1 asks for E1 "on both corpora", and SC1 lists S5 and S7.
The plan uses "the two corpora" for CodeRouterBench and the live web-dev set (plan S0.9 table: the
paid model "is also in CodeRouterBench, so it links the two corpora"), while S1.8 uses "both
corpora" for CodeRouterBench and LLMRouterBench.
- **(a) CodeRouterBench in S5 (replay, the k grid) and the live web-dev set in S7 (1–2 models held
  out, exploratory; S0.9 says the grid is replay-only) (rec.: the reading of the signed-off text).**
- (b) CodeRouterBench and LLMRouterBench, both in replay. LLMRouterBench was to become a primary
  corpus only if DP1b failed (it passed), and its Fisher-anchor use is S5.6 (optional).
- (c) All three.
- Nothing on a second corpus starts in S5 without a ruling.

**Ruled 2026-11-26: O3 (a).**

---

## 10. Stream ids (30–39)

| Id | Stream | Used by | Status |
|---|---|---|---|
| — | none | §1 (the noise-aware v2 reuses stream 21's probes; no new draw) | — |
| 30 | `s5_sim` | simulated data in S5 unit tests | reserved; registered with its first use |
| 31 | `s5_s51_probes` | S5.1 probe draws at k > 0 | reserved |
| 32 | `s5_e1_random` | E1 arm A1 | reserved |
| 33 | `s5_e1_stratified` | E1 arm A2 | reserved |
| 34 | `s5_e1_variant` | E1, one task per problem (S0.5; §5) | reserved |
| 35 | `s5_e3_noise` | E3 noise draws | reserved |
| 36 | `s5_s51_sim` | S5.1 σ_γ simulation | reserved |
| 37–39 | — | spare | reserved |

Each id is registered in `stats.STREAM_IDS` in the commit that first uses it.

---

## 11. Open points and rulings (summary)

All ruled 2026-11-26 (reviewer check of checkpoint 1, approved by the user).

| # | Point | Recommendation | Ruling |
|---|---|---|---|
| N1 | Noise model | (a) two rates per group, the same for every model; uninformative verdicts update nothing | (a) |
| N2 | Rate level | (c) per group, shrunk toward the pooled rate, κ by the ANOVA estimator per rate | (c) |
| N3 | Rate training pool | (a) the scored population's training folds, 7 known models | (a) |
| N4 | v2's non-conjugate update | (a) the exact Beta mixture | (a) |
| N5 | Laplace update | (a) Fisher scoring, expected-information covariance | (a) |
| N6 | The rate fit's small-count behaviour | (d) Jeffreys pseudo-counts and a κ floor | (d), κ ≥ 10 for both rates, and an undefined rate when the pool has no signal cell of a kind (§1.4); a new logged version; v3 uses it |
| V1 | v3's decision quantity | (a) M's mean acceptance over the group's training tasks, plug-in | (a); the posterior-averaged variant logged |
| V2 | Known models in-stream | (a) frozen at the training fit | (a) |
| V3 | v4's base | (a) v1's table plus the policy; the onboarding layer as DP2 rules | (a) |
| V4 | v4's ladder target | (a) the group's best direct model | (a) |
| V5 | Accept on UNKNOWN | (a) v4 as planned; (b) proposed for S5.5 | (a) for checkpoint 2. An accept-on-UNKNOWN classifier may be proposed in the S5.5 brief as its own logged candidate; it falls outside C2 as CLAIMS defines it, and counts toward C2 only through its own CLAIMS amendment |
| S1 | S5.1 predictive | (a) posterior predictive, plug-in beside it | (a) |
| S2 | σ_γ's low recovery | (a) report, with a coverage simulation | (a) |
| E1 | The comparator's outcomes in A1/A2 | (a) the arm's own probes | (a) |
| E2 | One task per problem in E1 | (a) yes, the variant drawn per seed | Not an open point: S0.5 requires it; (a)'s mechanism (stream 34) |
| E3 | Released ACRouter | on its 67 tasks only, paired there | as recommended |
| E4 | Matching rule | (a) the cheapest traced point with acceptance ≥ A | (a) |
| E5 | E3's signal pattern | (a) the real no-signal mask | (a) |
| D1–D9 | DP2's decision rule | §6 table as first written | Option (ii), CLAIMS A7: §6 as rewritten |
| O1 | Probe limits against the k grid | (b) E1's probe arms outside S0.13's caps (CLAIMS amendment) | (b), CLAIMS A6 (also covers S5.1's probe draws) |
| O2 | In-stream k on the grid | (a) A3 once per grid value with cap = k | Restated (§9): A3 per cap, labelled by its cap, at its realised k, not a DP2 look |
| O3 | "Both corpora" | (a) CodeRouterBench (S5) and live web-dev (S7) | (a) |

---

## 12. Checkpoint 2 implementation pins (committed before their code)

Details the rulings leave to the implementation, fixed here before the code. Each is a reading of
the ruled text; the ones the reviewer should check first are marked **(reading)**.

### 12.1 Router v3 (§2)

- **Fit per fold** on the known models' training folds: `ability.fit(kind="hier")` on their S0.1
  outcomes, groups = the training tasks' true S1.1 families; `difficulty.fit` on the fitted b and the
  training tasks' `content_text`; v1's parts without M; the N6 verifier rates. The fit calls
  `guards.check_non_transductive` itself (training task ids against the scored fold's task ids,
  derived from `ctx.exclude_problems`), besides the guards inside `ability.fit` and
  `difficulty.fit`.
- **M in the menu:** per group g, â_g(M) = mean over g's training tasks of σ(μ_g + m_δγ − b_q), with
  m_δγ the posterior mean of δ + γ_g (V1 (a), plug-in). Cost: the mean cost of M's probes in g, or of
  all its probes when g has none (as v2); no probe, no entry (k = 0 equivalence). The
  posterior-averaged variant (`router_v3_pavg_*`) uses σ((μ_g + m − b_q) / √(1 + π v / 8)), v the
  offset's posterior variance.
- **Evidence:** a probe uses its training task's true group and fitted b_q; an exploration call or a
  verified plan call uses the scored task's predicted group and b̂_q. A scored task with no text is
  routed by the pool row and never explored (S4 spec §4.1); should a b̂_q still be needed, it is the
  mean fitted b of the predicted group's training tasks.
- **Stopping:** after every update the offset SD is checked for every exploring group (δ is shared),
  and every group not out of budget re-enters M at its new â_g. A group out of budget enters M once at
  the k = 0 value (δ at the pool, γ = 0).
- **The S4-protocol run** (`router/experiments/s5_v3.py`): the protocol of `s4_v2.run` (all tasks
  scored, cap 100, three populations, seeds 0–4, both pairings, every model held out), so v3 is
  comparable with the logged v2 rows; per row v3 against v2 (N6, the same probes) paired, and the
  S4 comparators; all S2 metrics on the gate seed. The garbage and one-sided shuffled-label checks run
  as unit tests on the headline (both pairings).

### 12.2 Router v4 (§3)

- **(reading) The ladder is a menu candidate.** Per group, v4's menu is v1's menu (direct dispatch
  to each model, then the fixed two-rung cascade) plus the group's cheap-first ladder with rescue
  truncation; Rule A with v1's margin m chooses among them on shrunk training acceptance and mean
  cost, as v1. So v4 equals v1 in a group where the ladder does not win, and v4's margin is the m that
  E2 traces. The ladder column is shrunk with v1's κ (v1's other entries are unchanged) toward its
  pool value, the mean of every training task's outcome under its own group's ladder.
- **Ladder inputs** per group (training tasks of the true family): target = the direct model with
  the highest shrunk acceptance (`lookup.best_direct`, ties to the cheaper); c_i = the group's mean
  cost of model i plus `VERIFIER_RUN_USD` × the share of i's cells in the group where the verifier
  ran; q_i = the group's frequency of a PASS verdict for i (plus UNKNOWN in accept mode), shrunk as
  v1's table with its own ANOVA κ. Every rung is verified; the last rung's output is accepted
  whatever its verdict (as the fixed cascade and `rescue.Walk`).
- **Rescue classifier** per fold: trained on the walks of the training tasks along their own true
  group's ladder; inner folds `difficulty.grouped_folds` over problems; the group feature is the true
  family on training rows and the predicted group at decision time; t for L = 2.0 points (P11). The
  ladder column's training acceptance and cost use the calibrated out-of-fold give-up decisions.
- **At decision time:** the predicted group's chosen candidate; for the ladder, after a rung that
  does not end the task with a later rung left, give up when the calibrated P < t. No budget cap
  (P12).
- **Names and run** (`router/experiments/s5_v4.py`): `router_v4` (escalate, C2's mode) and
  `router_v4_accept`, all eight models known, three populations, seeds 0–4, against `router_v1` in
  the same mode (paired) and the `s4_v1` references (`best_single`, `cellbest_pred`,
  `ruleA_escalate_pred`, `fixed_cascade_escalate`); all S2 metrics on the gate seed; per fold t, the
  ladders and the give-up count. The onboarding layer (v4 with v2 or v3 underneath) depends on DP2
  and is not built in checkpoint 2; the m and L traces are checkpoint 3 (E2).

### 12.3 E1 (§5)

- **(reading) k for A1 and A2.** A1 and A2 are fixed-k arms (D3): their grid k is the number of
  calibration probes, which is the information both the arm and k-matched DimensionBest receive
  (E1 (a)). In A1 and A2 the posterior is fixed after the probes (no exploration and no in-stream
  update), so the router learns from exactly the k probes. A5's count (every call to M, routed calls
  included) is reported beside every A1 and A2 row as `k_a5`, for the arm and for the comparator
  (whose routed calls to M are counted the same way). A5's reason, "the comparator gets at least as
  many labels as the router learns from", holds with equality.
- **Scored stream:** per seed, one task per problem among the population's development tasks
  (stream 34; problems in sorted order, the task drawn uniformly among the problem's tasks). In each
  fold only the selected tasks of the scored fold are replayed; training uses every task of the other
  folds. The selection is shared by every held-out model, arm, k, pairing, posterior and comparator,
  A0 included.
- **Probe sets:** drawn once per (seed, held-out model, fold, k) and given to the v2 posterior, the
  v3 posterior and k-matched DimensionBest; routers never draw their own. The generator for a
  (seed, fold, model index j in the sorted model list) is `stats.rng(1000 · seed + 10 · fold + j,
  stream)`. A1 (stream 32): one permutation of the training tasks where M is available; the probes at
  k are its first k (nested over k). A2 (stream 33): per k, k split over the training groups in
  sorted order as evenly as possible (the first groups take the remainder), within a group over its
  difficulty bands (terciles of the v3 fit's b within the group, sorted low to high) the same way;
  within a stratum the first tasks of a permutation; a stratum short of tasks passes its remainder to
  the next band of its group, then to the next group (wrapping).
- **Labels:** `gt_probes`, every probe by the ground truth (exact); `verifier`, every probe by the
  verifier (UNKNOWN counted in k, never a label), noisy under the N6 rates for both posteriors.
- **Comparator:** k-matched DimensionBest given the probe tasks and labels (a new class in the S5
  experiment code; `baselines/lookup.py` is unchanged, so S2–S4 outputs are untouched), its probe
  cost equal to the arm's.
- **A3:** v2 and v3 as built (N6 rates, the S0.13 limits, stream 21 probes), caps 10, 25, 50, 100,
  on the same one-task-per-problem stream; comparator k-matched DimensionBest at the realised k per
  fold with A5's label mix and its own draw (as S4).
- **Rows:** per (population, seed, held-out model, pairing, arm, k or cap): acceptance and cost of
  v2, v3, the comparator and A0 (v1 without M); v3 against v2, v3 and v2 against the comparator and
  against A0 (gap, saving; CIs on the gate seed, 2,000 resamples on the DP2 population and pairing,
  1,000 elsewhere); the number of tasks whose decision differs between v3 and v2; `k_a5`; whether k
  is reached.
- **Output:** `router/experiments/s5_e1.py` writes `out/s5_e1_*`; `router/experiments/s5_dp2.py`
  reads them and writes `out/s5_dp2.*` by §6.

### 12.4 S5.1 (§4)

- **Scored task's group and difficulty:** the predicted group (the router's information) and b̂_q
  from the difficulty predictor; a task with no text takes the pool (μ the training-weighted mean, b̂
  the mean training b).
- **Probes:** per (seed, fold, held-out model) one permutation of the training tasks where M is
  available (stream 31, generator as §12.3); the probes at k are its first k (nested), the same for
  every comparison model. k ∈ {0, 10, 25, 50, 100}; a k above the available count is "not reached".
- **The 1PL** gets its own difficulty predictor, `difficulty.fit` on the 1PL's fitted training b
  (the hierarchical model's predictor is trained on the hierarchical b). M's θ prior: mean and SD of
  the known models' θ (never θ = 0).
- **The lookup table as a probability model:** v2's per-group Beta (prior from the known models'
  shrunk direct acceptances, P8 (a)) updated by the probes of the group (exact under `gt_probes`,
  N6-noisy under `verifier`), predicting its mean for every scored task of the predicted group; a
  pool-routed task gets the mean of the known models' pool acceptance. The pool base rate is the
  Beta's prior mean (the floor).
- **Scores:** log-likelihood per task (natural log, p clipped to [10⁻¹², 1 − 10⁻¹²], the clipped
  count reported) and Brier, per (population, seed, held-out model, k, model, labels), each scored
  task once per seed; on the gate seed, paired cluster-bootstrap CIs (1,000) of the hierarchical
  model's difference from each other model.
- **Rankings:** per (seed, fold, k), the Spearman correlation between the eight models' δ posterior
  means from their k probes (each held out in turn) and their δ from a hierarchical fit on all eight
  models on the same training folds.
- **σ_γ simulation** (stream 36): per population, the gate seed's fold-0 fit; 20 data sets simulated
  from it (the fitted μ, δ, b; γ redrawn from N(0, σ̂_γ²)), refitted; reported: σ_γ's recovery and the
  coverage of the 90% Laplace interval of δ + γ_g for each model held out in turn after 25
  ground-truth probes.
- **Output:** `router/experiments/s5_s51.py` writes `out/s5_s51_*`.

---

## 13. Checkpoint 3 implementation pins (committed before their code)

Written after the reviewer check of checkpoint 2 (2026-11-28) and before any E2 or E3 code. E2 and E3
on the development split are development figures (S0.7). E1–E3 are scored once on the evaluation
population in S7.1, so no claim verdict (C2 included) is taken here.

### 13.1 The forced-ladder version `router_v4_ladder` (ruling 3 of the checkpoint 2 review)

- **Fit:** identical to `router_v4` in the same mode, with the same m and L: v1's parts, the
  per-group cheap-first ladders, the rescue classifier and t (§12.2).
- **Table:**
  - Every group whose ladder has at least two rungs (so a decision point can occur) takes its ladder
    with rescue truncation, whatever Rule A chose.
  - A group whose ladder is the target alone keeps `router_v4`'s choice.
  - The pool row (a task with no text, or with a predicted group not in the table) is `router_v4`'s.
  - The two versions differ only in multi-rung groups where `router_v4` did not choose the ladder.
- **At decision time:** as `router_v4` (§12.2).
- **Names:**
  - `router_v4_ladder` (escalate) and `router_v4_ladder_accept`.
  - The suffixes `_m{m}` and `_L{L}` are added off the default point (m = 0.02, L = 2.0), as for
    `router_v4`.
- **Status:**
  - A logged version reported beside `router_v4` in E2. C2's comparison stays on `router_v4`, as
    ruled.
  - It is checked with the one-sided shuffled-label check, both modes, on the headline, gate seed,
    with `N_SHUFFLES` shuffles.
- **Tests (toy data):**
  - The table rule.
  - Equality with `router_v4` where `router_v4` already chose the ladder in every multi-rung group.
  - The names.

### 13.2 The ladder references (given the truth; not router versions)

These are built on `router_v4_ladder`'s fitted parts in each fold, at m = 0.02 and L = 2.0. They use
the same ladders, the same decision-time predicted group and the same decision points. Only the
classifier's P is replaced:
- **`ladder_perfect_truncation[_accept]`:** at each decision point, P is replaced by the truth of the
  classifier's own label:
  - y = 1 when any later available rung of the ladder succeeds under S0.1 on the scored task
    (`rescue.decision_rows`);
  - it gives up iff y = 0.
- **`ladder_untruncated[_accept]`:** never gives up (P is replaced by 1).

These two references are labelled as given the truth. They are never in the candidate list and never
a matching comparator. The following are reported (development figures) for `router_v4_ladder` at
each L of its trace, against both references:
- the paired gap and saving, with CIs on the gate seed;
- on point estimates, the share of the perfect-truncation saving that the classifier realises:
  (cost_untruncated − cost_ladder) / (cost_untruncated − cost_perfect), with the acceptance gap to
  each reference beside it; undefined when the denominator is 0.

The plan's "$6.0 vs $41.0, Always-Opus $34.0" is Route Anything's figure (an oracle verifier, on its
own tasks). These references are not compared with it.

### 13.3 E2 (§7)

**Run setup:**
- **Population:** the headline development split as `s4_v1.inputs()`: 195 tasks, complete case,
  every task with an X13 record.
- **Seeds and folds:** seeds 0–4 with `stats.dev_folds`; gate seed 0.
- **CIs:** paired cluster-bootstrap CIs over problems (`s2_baselines.compare`, 1,000 resamples).
- **Context:** as S2 (`s2_baselines`), with the content, the problems, `embeddings.verify()` (sha256)
  and `embed` for LinUCB and kNN.
- **v2 and v3:** with no new model they equal v1 (§2, §3), so they are not run separately.

**Traced router versions.** Each point is its own logged version, named by its parameters.
- `router_v1`, `router_v1_accept`: m ∈ {0, 0.01, 0.02, 0.05, 0.10}, so 5 points each.
- `router_v4`, `router_v4_accept`: two one-dimensional traces through the default point, the m trace
  at L = 2.0 over the five m and the L trace at m = 0.02 over L ∈ {0.5, 1.0, 2.0, 4.0}, so 8 distinct
  points each.
  - This is our reading of §7's "over m … and over L". It is not the 5 × 4 grid, which would give
    v4 four times v1's candidates in the match.
- `router_v4_ladder`, `router_v4_ladder_accept`: the L trace at m = 0.02, so 4 points each.

**Other policies:**
- The §13.2 references.
- Every R2 baseline, `baselines.run.default_baselines` (S2's list): `best_single`, `random`, `always_*`
  for each of the eight models, `dimension_best`, `dimension_best_cost_aware`, `source_best`,
  `cellbest_pred`, `cellbest_true`, Rules A and B in both modes with predicted and true cells,
  `zero_loss_true`, `zero_loss_pred`, both fixed cascades, `linucb` and `knn`.

**Families and comparators for matching:**
- **Families:** v1 (5 points), v1 accept (5), v4 (8), v4 accept (8), v4 ladder (4) and v4 ladder
  accept (4).
  - A family is matched only from its own points. Families are never pooled.
  - C2's row is family v4 against `ruleA_escalate_pred`.
- **Comparators:**
  - From §7: `best_single`, `cellbest_pred`, `ruleA_escalate_pred` (C2's bar),
    `dimension_best_cost_aware` and `fixed_cascade_escalate`.
  - Added: `zero_loss_pred` and `zero_loss_true`, because C2's test in CLAIMS names Route Anything's
    zero-loss direct-dispatch route. `zero_loss_true` is labelled as given more information.

**Matching (E4 (a)).** Per (run, seed, family, comparator), with A the comparator's acceptance in the
same run and seed:
- The candidates are the family's points with acceptance ≥ A − 10⁻⁹ points.
- The matched point is the cheapest by cost per task (ties to the higher acceptance, then the name).
- Reported: the point, its acceptance and cost, and its gap and saving against the comparator.
  - Point estimates are reported for every seed.
  - The paired CI is given on the gate seed. It is conditional on the selected point, because the
    selection is not repeated inside the resamples. The report says so.
- If no point reaches A, the row reads "not matched". The family's highest-acceptance point (ties to
  the cheaper) is reported with its gap and saving.

**C2's row: labels, not a verdict.** The labels are "saving > 0 on the point estimate" and "saving CI
above 0", each given as yes or no.

**Per point.** Every traced point, reference and baseline gets:
- in every seed: acceptance, cost per task and the give-up count;
- on the gate seed:
  - every S2 metric (`s2_baselines.row`), with CPAT at the floor of the best single model's
    acceptance in that run ("not defined" below it) and regret;
  - paired CIs against `best_single`, `cellbest_pred`, `ruleA_escalate_pred` and
    `fixed_cascade_escalate`.

**Released ACRouter (E3 as ruled):**
- It is scored on its 67 covered tasks (`acrouter.covered`), on the gate seed with seeds 1–4 beside.
- Every traced point, reference and baseline is restricted from its 195-task out-of-sample outcomes
  (no refit) and paired with ACRouter on the 67, with gap and saving (CIs on the gate seed).
- The matching above is repeated on the 67 with ACRouter as the comparator.
- It is labelled as a subset and never placed in the 195-task tables.

**Sweeps (gate seed):**
- **Price:** ×0.5 and ×2 for each model in turn (16 runs). That model's cost column in the matrix is
  scaled, so fitting and scoring both see the new price.
- **Verifier cost:** ×10 and ×100, with ×1 as the main run.
  - `ctx.verifier_usd` (fitting) and the scored verifier cost are scaled together.
  - The scored cost uses `run_dev(..., verifier_scale=…)`, a new argument whose default 1.0 leaves
    S2–S5 outputs unchanged.
- **Every run:** each traced point, reference and baseline is refitted and the matching is redone.
- **Reported:**
  - each run's per-point rows and matched rows;
  - for every reported number, its minimum and maximum over the 16 price runs;
  - the ×10 and ×100 values beside ×1.
- ACRouter is not swept.

**CRUXEval ≥ 0.8 sensitivity (gate seed).** Decisions are fitted under the main rule and scored under
the lenient one (`run_dev(cruxeval_lenient=True)`, as S4), for every point, with the matching and its
CIs redone.

**Checks:**
- The m = 0.02 points of `router_v1` and `router_v1_accept` reproduce `s4_v1`'s headline acceptance
  and cost per seed.
- `router_v4` and `router_v4_accept` at the default point reproduce `s5_v4`'s.
- `s4_v1` reruns byte-identically after the `run_dev` change.
- Every CSV output is byte-identical over two runs.

**Output:** `router/experiments/s5_e2.py` writes `out/s5_e2_*`. Per-point rows carry their run, seed,
family and parameters, so one match can be recomputed from the CSV.

### 13.4 E3 (§8)

**Run setup:**
- **Population, seeds and folds:** as E2 (headline, seeds 0–4, gate seed 0).
- **Verifier:** one `NoiseVerifier` per (seed, mask, type, ε), built over the population's 195 × 8
  cells, so a cell gives the same verdict in training and in scoring.
  - The truth is S0.1 under the main rule.
  - Routers and baselines are fitted and scored with it as `ctx.verifier`.
  - Acceptance is scored by the S0.1 truth, as always.
- **New `NoiseVerifier` arguments.** Both defaults leave S2 unchanged.
  - `stream`: the default is `verifier_noise`. E3 uses `s5_e3_noise`, id 35, registered in the
    commit that first uses it.
  - Per-task rates: a float, or a Series over tasks.
- **Common random numbers:** one uniform per cell per seed, in sorted (task, model) order, is shared
  by every type and ε. A cell flipped at ε = 0.1 is therefore also flipped at 0.2.

**Noise types:**
- `uniform`: false pass = false reject = ε.
- `one_sided`: false pass = ε, false reject = 0 (the main one-sided type).
- `false_reject_only`: false pass = 0, false reject = ε (the variant beside it).
- `difficulty`: false pass = false reject = ε_q, with ε_q = min(1, 2ε · ρ_q).
  - ρ_q is the task's rank by the eight models' mean failure rate (ascending, so the hardest task
    has the largest), divided by n. Ties take the average rank.
  - The realised mean of ε_q is reported. Before clipping it is ε(n + 1)/n.
  - That difficulty-linked noise applies to both rates is our reading.

**ε and the mask:**
- **ε:** {0, 0.1, 0.2, 0.3}. ε = 0 is run once per mask, since every type is the same there.
- **Mask (E5 (a)):** the main runs keep the real no-signal mask. Every cell whose real-verifier state
  is not SIGNAL gives UNKNOWN and charges no run.
- **Variant (b):** every cell gives a simulated verdict. It is labelled as a variant.

**Policies:** `router_v1`, `router_v1_accept`, `router_v4` and `router_v4_accept` at the default
point; `ruleA_escalate_pred`; `fixed_cascade_accept`; `fixed_cascade_escalate`; and `best_single`.

**The real-verifier result:** the same policies under `ReplayVerifier`, with the same seeds and folds
(E2's rows). The ε = 0 rows report the S0.1 truth on signal cells, which is not the real-verifier
result; both are reported.

**Rows.** Per (mask, type, ε, seed, policy):
- acceptance, cost per task and the give-up count;
- the realised false-pass and false-reject rates over the cells the verifier can judge;
- paired gap and saving against (i) the same policy under the real verifier and (ii)
  `ruleA_escalate_pred` under the same noise, with CIs on the gate seed (1,000 resamples).

**Tests:**
- The default stream reproduces the earlier draws.
- Per-task rates.
- Common random numbers across ε (nested flips).
- The mask.
- The ρ_q tie rule.

**Output:** `router/experiments/s5_e3.py` writes `out/s5_e3_*`. Every CSV output is byte-identical over
two runs.

---

## Change log

- 2026-11-26: §1 written before any S5 code.
- 2026-11-26 (implementation notes for §1, after the code, before the run): a training pool with
  signal cells of one kind only (successes but no failures, or the reverse) cannot estimate the
  missing rate; `core.noise` sets it to 0 there. An update with fitted rates (0, 0) is the exact
  likelihood and is counted as an exact update. (Corrected below after the run: the case does
  occur on the headline.)
- 2026-11-26: §2–§11 written (checkpoint 1, step 2), before any v3, v4, S5.1, E1, E2 or E3 code.
- 2026-11-26 (after the `router_v2_noisy` run; measured, nothing in the code changed; new open
  point N6 for the reviewer):
  - **Zero-event false-pass rate on the headline.** No headline training fold has a signal-bearing
    false pass (x_f = 0 for every group in all 400 fits), and 2 of the 400 fits have no
    signal-bearing failure at all (n_f = 0, so F is set to 0 by the rule above). The pooled and every
    group's f is therefore 0 on the headline, and a headline PASS updates as an exact one (only FAIL
    is read as noisy). A rate of 0 estimated from 0 events in at most 10 cells per group is an
    overconfident estimate.
  - **κ = 0 from the ANOVA estimator with tiny counts.** On `sensitivity` the estimator gives
    κ_f = 0 (no shrinkage) in every fit: the groups' within-group variance is 0 when every group
    has x_f = 0 or x_f = n_f. HumanEval there has n_f = 1 with x_f = 1 in most fits, so f = 1.0 and
    1 − r − f ≤ 0, and its verdicts update nothing (280 of its 400 fits). On all-eligible κ_f lies in
    [0.64, 13.9] and HumanEval's f reaches 0.475.
  - **N6, the small-count behaviour of the rate fit.** Options: (a) as built (N2 (c)); (b) a
    Jeffreys pseudo-count on every raw and pooled rate, (x + ½) / (n + 1), before shrinkage, so no
    rate is exactly 0 or 1 from a handful of cells; (c) κ floored at a value fixed now, for example
    κ ≥ 10 cells, so a group's own cells outweigh the pool only beyond that; (d) (b) and (c)
    together. **Rec. (d)**: (b) removes the zero-event rate on the headline, (c) removes the κ = 0
    degeneracy on `sensitivity`. A ruling other than (a) is run as its own logged version
    (`router_v2_noisy` stays logged as run).
  - **What (b)–(d) give on these fits** (computed from `s5_v2_noise_rates.csv`): the headline's
    pooled Jeffreys F is 0.033 to 0.25 (median 0.042) where n_f > 0 (n_f median 11), but **0.5** in
    the 2 fits with n_f = 0, which makes every PASS there close to uninformative. On `sensitivity`
    HumanEval's f in its 280 fits with x_f = n_f = 1 becomes 0.108–0.152 under (c) alone and
    0.148–0.203 under (d). (These are the pooled and the one-group values; under (d) each group's f
    is its Jeffreys rate shrunk toward the Jeffreys pooled rate with κ ≥ 10.)
- 2026-11-26 (rulings; reviewer check of checkpoint 1, approved by the user; recorded before any
  code they govern):
  - N1–N5 (a), (c), (a), (a), (a); V1–V4 (a) (the posterior-averaged v3 variant logged); V5 (a) for
    checkpoint 2, an accept-on-UNKNOWN classifier only as its own S5.5 candidate outside C2 as
    defined; S1, S2, E1, E3, E4, E5 as recommended; O1 (b) with CLAIMS A6; O3 (a).
  - N6 (d) with one change: an undefined rate when the training pool has no signal cell of a kind,
    replacing "missing rate is 0" for the new level; specified in §1.4 (level `group_shrunk_n6`),
    run as a new logged version; `router_v2_noisy` stays logged as run.
  - E2 is not an open point (S0.5): one task per problem, stream 34 (§5).
  - O2 restated (§9): A3 per cap, labelled by its cap, at its realised k, not a DP2 look.
  - DP2: option (ii), CLAIMS A7; §6 rewritten to the ruled rule. How A7 combines with D6 (the same
    5 of 8 models meeting both conditions) is our reading, stated in §6 and flagged for the
    reviewer.
  - §12 added: checkpoint 2 implementation pins (v3, v4, E1, S5.1), including two readings for the
    reviewer: k for A1 and A2 is the probe count, A5's count reported beside (§12.3); the v4 ladder
    is a menu candidate under v1's margin (§12.2).
- 2026-11-27 (checkpoint 2 implementation notes, after the code; nothing here changes a ruling):
  - §12.4, the σ_γ simulation's coverage: the true offset in the fitted frame is
    μ_g + δ_m + γ_m,g − μ̂_g (the simulation's logit for an average item minus the 7-model refit's
    μ̂_g), so the coverage includes μ̂_g's error, as the router's plug-in μ_g does. b is fixed at the
    fitted values; γ is redrawn per data set.
  - §12.3: the A3 rows carry two comparators (`cmp_v2`, `cmp_v3`), each matched at its own router's
    realised k; the `cmp_*` columns of the A1 and A2 rows are the given-probe comparator.
  - The byte-identity checks compare every CSV output of a script over two runs (and every file of
    `s5_s51`); the JSON summaries hold configuration only, except `s5_v4.json` (the shuffled-label
    results).
  - A smoke run of `s5_e1` (headline, seed 0, `gt_probes`, k ∈ {10, 100}) timed the script before
    the DP2 evaluator was committed; its A1 rows were not read. The full E1 run and DP2 came after
    the evaluator's commit (`f40970d`).
- 2026-11-28 (reviewer check of checkpoint 2, approved by the user; recorded before any checkpoint 3
  code):
  - Accepted: the A7-with-D6 reading and the A1/A2 k reading (CLAIMS A8, merged from `main`
    `fe994a3`).
  - Accepted for v4 as the router: v4's ladder as a menu candidate. A logged forced-ladder version,
    `router_v4_ladder`, is reported beside it in E2, and the shortfall against perfect truncation is
    measured.
  - §13 added: checkpoint 3 implementation pins for `router_v4_ladder`, the ladder references, E2
    and E3.
  - Three readings for the reviewer:
    - v4's m and L traces are two one-dimensional traces, not a grid (§13.3);
    - `router_v4_ladder` keeps `router_v4`'s choice in single-rung groups (§13.1);
    - difficulty-linked noise applies to both rates (§13.4).
  - E2's matching comparators add `zero_loss_pred` and `zero_loss_true`, because C2's test names the
    zero-loss route.
- 2026-11-28 (checkpoint 3 implementation notes, after the code; no ruling or §13 pin changes):
  - §13.2: the references read the S0.1 truth under the main rule in every run, including the
    CRUXEval ≥ 0.8 run, where only the scoring is lenient. A task handle carries the opaque task key,
    so the reference maps it back to the task id.
  - §13.3: after the first full run, two changes were made to the outputs, before any number was
    written into the versions log.
    - Each per-point row gained the count of tasks decided differently from v1 in the same mode at
      the same m (for v4 and v4 ladder points).
    - The ladder and ACRouter CI columns were renamed to `gap_vs_<ref>_lo` / `_hi`.
    - Every value present in the first run is unchanged (compared column by column), and the rerun
      is byte-identical over two runs.
  - `run_dev(verifier_scale=…)` and `NoiseVerifier(stream=…, per-task rates)` keep their defaults.
    `s4_v1` reran byte-identically, and the earlier `NoiseVerifier` tests pass unchanged.

