# S5.5 spec: improve, re-test and freeze the candidate list (pre-registration)

_Written 2026-11-29 on branch `s5-improve` (from `main` at `3db8459`), before any S5.5 code or
run. Status: **draft for the checkpoint 1 review**; nothing in it is ruled. Each section is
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

**Where the figures come from.** Every figure quoted in §1–§3 and §6 is recomputed from committed
outputs by one read-only script, `router/experiments/s5_5_cp1.py` (§6.4), which writes
`out/s5_5_cp1_*.csv`. A figure quoted from `S5_versions.md` names its source file there.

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
