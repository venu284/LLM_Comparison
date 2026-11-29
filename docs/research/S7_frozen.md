# S7 freeze manifest (prose)

_Written 2026-11-29 on branch `s5-improve`, from `docs/research/S5_5_spec.md` §9.7 with the rulings
of the checkpoint 1 review. The machine-readable manifest is `router/experiments/s7_frozen.json`,
and the S7 code reads only that file (`router/experiments/s7_run.py`). This page explains it. Where
the two differ, the JSON governs._

**Manifest sha256:** `d77674f304bff49a1a91b2de66fec85805c40a37021c4d1f353b000333b68627` (`router/experiments/s7_frozen.json`, as committed).
It replaces `498c86f8…92cb` (commit `6484c82`), whose cell-predictor field was free text; see the
S5.5 spec's change log, 2026-11-30.

**The tag.** The reviewer tags the commit that last changed the JSON, after the user approves.
`s7_run.verify(tag)` refuses to run S7 unless all of these hold:
- the tag resolves to commit C;
- the JSON at C has the loaded file's sha256;
- C is the last commit that changed the JSON;
- `router/sim/selection.py` has the manifest's sha256;
- MiniLM's files match their pins;
- the S2.5 cell predictor, rebuilt from its training set, matches its fingerprint.

`stats.cross_fit` separately refuses evaluation tasks unless `frozen=True` and the tag exists.
Nothing in S5.5 touched the evaluation population.

## List (a): the candidate list for per-fold selection

16 candidates, in manifest order: `router_v1_m0`, `router_v1_m0.01`, `router_v1`, `router_v1_m0.05`, `router_v1_m0.1`, `router_v1_m0.15`, `router_v1_m0.2`, `router_v1_m0.3`, `router_v1_accept_m0`, `router_v1_accept_m0.01`, `router_v1_accept`, `router_v1_accept_m0.05`, `router_v1_accept_m0.1`, `router_v1_accept_m0.15`, `router_v1_accept_m0.2`, `router_v1_accept_m0.3`.

- `router_v1` and `router_v1_accept` over `MS_EXT` = {0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30}
  (L1 (a), L2 (a), I1 (a)).
- v4 is not in it (K4 (b), re-applied on the extended traces: v4's matched saving equals v1's in every
  seed).
- No S5.5 candidate is in it (K5 (d): `router_v4_uacc`, `router_v4_pool`, `router_v4_pool_accept`,
  `router_v1_knn` and `router_v1_knn_accept` were not kept).
- Never in list (a): the R2 baselines, the references given the truth, v2 and v3, and
  `router_v4_ladder`.

The keep decisions and their figures are in `docs/research/S5_5_versions.md`.

## List (b): what S7 runs whatever is selected

From S5.5 spec §3.2, with the outcomes of K2, K4 and I4'. The JSON's `list_b` names every version
by code.
- **The selected procedure:**
  - the headline complete case (the gate), with the `sensitivity` and all-tasks views beside it
    (R10);
  - SC2.
- **v1's traces:** `router_v1` and `router_v1_accept` over `MS_EXT` (C2's A9 comparison; E2).
- **v4's traces:**
  - `router_v4` and `router_v4_accept`: the m trace over `MS_EXT` at L = 2.0, and the L trace
    {0.5, 1, 2, 4} at m = 0.02;
  - **C2's v4 is `router_v4` as built** (I4', chosen after the development figures: `router_v4_pool`
    was not kept).
- **The forced ladder and the references:** `router_v4_ladder` (both modes, the L trace),
  `ladder_perfect_truncation` and `ladder_untruncated` (both modes), for C2's shortfall rule.
- **E1:**
  - `router_v2_noisy_n6_{gt_probes,verifier}` and `router_v3_{gt_probes,verifier}`, in arms A0–A3;
  - `KMatchedGiven`, and k-matched DimensionBest at the realised k;
  - the three populations, restricted to `splits.EVAL`, one task per problem per seed;
  - v2 (N6) is the onboarding layer (K2 (d)); v3 is the ablation (DP2 no).
- **E3:** `router_v1`, `router_v1_accept`, `router_v4`, `router_v4_accept`, `ruleA_escalate_pred`,
  `fixed_cascade_accept`, `fixed_cascade_escalate` and `best_single`, on the real mask and the
  all-signal variant.
- **The R2 and S2 baselines:** every `baselines.run.default_baselines` name. C2's bar is
  `ruleA_escalate_pred` (O19).
- **The released ACRouter,** on the evaluation tasks it covers, labelled as a subset.
- **S5.5 candidates that were not kept are not run** (L3).

## The selection rule (SR2)

- **Code:** `router/sim/selection.py`, factory `make_rule`. The file's sha256 and the commit that
  added it are in the JSON.
- **Eligibility:** on the pooled inner out-of-fold scores, the 95% cluster-bootstrap lower bound of
  the paired acceptance gap is ≥ −2 points against `best_single` and against `cellbest_pred`, both
  fitted inside the same inner training sets.
- **Choice:** the cheapest eligible candidate. Ties go to the higher acceptance, then the manifest
  order, then the name.
- **Fallback (a):** the highest acceptance, flagged.
- **The bootstrap:** 1,000 resamples over problems, with one weight matrix per (seed, outer fold)
  from stream 46 `s7_select_boot`, keyed by the outer fold and shared across candidates.

## Settings

- **Seeds** 0–4. The gate seed is 0.
- **Resamples:** 2,000 for the gate (`N_BOOT_GATE`) and 1,000 elsewhere.
- **Folds:** 5 outer folds from `splits.csv` (`fold_seed{s}`); the 4 inner folds are the other outer
  folds.
- **Population:** the complete case of the headline set (S0.11) for the gate, with the R10 views
  beside it.
- **Sensitivity:** CRUXEval ≥ 0.8, fitted under S0.1.
- **Sweeps:** price ×0.5 and ×2 per model, and verifier cost ×10 and ×100, at the gate seed. The
  selection is redone in every sweep run (S7a (a)).
- **E1, E2 and E3** are frozen as in the S5 spec (§5, §7, §8, §12, §13), with populations restricted
  to the evaluation tasks.

## Stream ids

| Id | Stream |
|---|---|
| 40 | `s7_e1_random` |
| 41 | `s7_e1_stratified` |
| 42 | `s7_e1_variant` |
| 43 | `s7_probe_draw` |
| 44 | `s7_e3_noise` |
| 45 | `s7_label_shuffle` |
| 46 | `s7_select_boot` |

- All are registered in `stats.STREAM_IDS`. Stream 46 was registered at its first use (`49255f4`).
- S2's streams are unchanged: 3, 5, 6, 7, 8 and 10.

## The cell predictor (CLAIMS O3)

The S2.5 frozen predictor: 196 headline development tasks, cells code_completion|cruxeval, code_completion|he_completion, multi_language|hex_python,
the `content_text` field, P0.6's settings, and sklearn 1.9.1.

**Fingerprint.** The entry point recomputes it before use; the predictor is never pickled.
- training record sha256 `747f91fa2b6df0d56d1fc65bf6389d7c99b4777a6db56cb282a69535a1deafec`. This equals S2's committed record in
  `out/s2_baselines.json`;
- fit sha256 `491159398f8787194bbad5d32f60a9b66cdc2f3a3ef8e4ea4d201a554881b8a7`: the sha256 of its predicted probabilities on its training texts,
  rounded to 10⁻⁹.

**Which predictor S7 reads, per population** (the JSON's `cell_predictor.by_population`; ruling of
the checkpoint 2 review, S5.5 spec change log 2026-11-30). The setting covers the whole context, so
the readers are every policy fitted on the population that reads predicted cells
(`cells.fit_predictor`):
- v1 and v1 accept (list (a) and the traces);
- v2 and v3 in E1, through v1's `fit_parts`;
- v4, v4 accept and the forced ladder, through v1's `fit_parts`;
- every `_pred` comparator: `cellbest_pred`, the `_pred` Rule A/B tables and `zero_loss_pred`.

On one population they all read the same predictor.

| Population (code name) | R10 view | Cells | Outside the predictor's cells | Mode | Used for |
|---|---|---|---|---|---|
| `headline` | the gate's population | 3 | none | `frozen` | the S0.3 gate, SC2, E1 on the headline, E2, E3, C2, the sweeps, the CRUXEval ≥ 0.8 sensitivity |
| `sensitivity` | `sensitivity` | 7 | 4 | `refit_per_training_fold` | the R10 view beside the gate, E1 on `sensitivity` |
| `all_eligible` | `all_tasks` | 20 | 17 | `refit_per_training_fold` | the R10 view beside the gate, E1 on `all_eligible` |

- **The rule.** A population's mode is `frozen` exactly when every cell of its view is one of the
  predictor's three cells. Otherwise it is `refit_per_training_fold`: S4's P2 (a), where every
  reader refits the predictor on each training fold. The modes are derived by
  `s7_manifest.by_population` from the views' task labels, not written by hand.
- **The code.** `s7_run.candidates(..., population=)` reads the mode.
  - Under `frozen`, it rebuilds the predictor and refuses a fingerprint that differs from the
    JSON, before any fit. It also refuses a population with a cell outside the predictor's cells.
    It then puts the predictor on the context (`Context.cell_predictor`), and `cells.fit_predictor`
    returns it without fitting.
  - Under `refit_per_training_fold`, nothing is put on the context.
  - An unknown population is refused.
- **The development dry run** refits per training set (`s7_run.DEV_REFIT`), because its scored
  population is the predictor's training set.
- **The tests.** `tests/router/test_s7_run.py` checks which predictor each reader uses under each
  mode, on development tasks, and that a changed fingerprint is refused. It reports no figures.

## The embedding

`sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Every file's sha256 is in the
JSON and equals `embeddings.MINILM_SHA256` (tested). Loading uses safetensors only, offline, with
`trust_remote_code=False`. No version in list (a) reads it; `knn` and `router_v1_knn` (not kept) did.

## The dry run

`router/experiments/s5_5_dryrun.py` ran the whole nested pipeline from this manifest on the headline
development split, seeds 0–4, and read no evaluation task. Its outputs are byte-identical over two
runs. The figures are in `S5_5_versions.md` §6.

## Outputs

`router/experiments/out/s7_*`, byte-reproducible.
