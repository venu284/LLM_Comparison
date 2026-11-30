"""Statistics for every claim-facing number (S2.4; CLAIMS S0.6, S0.8, R8, R12-R14).

What lives here:

- `rng(seed, stream)`: every random draw in `router/sim/` (except the test fixtures in
  `sim/toy.py`) and `router/baselines/` comes from `np.random.SeedSequence([seed, stream_id])`,
  with the stream id taken from the table below;
- `bootstrap`: the paired bootstrap over tasks and the cluster bootstrap over problems
  (`problem_id`, from `problems.csv`). Both arms of a comparison are columns of one frame, so they
  share every resample. The cluster bootstrap is the one the gates use (S0.8): gate code calls
  `gate_interval`, which fixes the problem clusters, `N_BOOT_GATE` and `GATE_SEED`;
- `across_seeds` and `threshold_label`: the five seeds with the gate seed marked (R12), and the
  "at the threshold" reporting label (S0.8, O12);
- `cross_fit`: the nested cross-fitting driver (S0.6, O7);
- `dev_folds`: problem-grouped folds inside the development split, so that S2 and S5 can fit and
  score baselines out of sample without touching the evaluation population (S0.6, S0.7, R14).

Stream ids (`SeedSequence([seed, id])`). Ids 0 and 1 belong to S1.6 (development split and
outer folds, `router/data/splits.py`), 100 and up to the S1.7 audit samples. S2 owns 2-99:

| id | stream | used by |
|---:|---|---|
| 2 | `stream_order` | task order of a replay (`sim/stream.py`) |
| 3 | `probe_draw` | calibration-probe draw for a new model (S0.13) |
| 4 | `verifier_noise` | simulated verifier noise, E3 sensitivity only (`sim/verifier.py`) |
| 5 | `random_baseline` | the Random baseline's choices |
| 6 | `bootstrap_task` | paired bootstrap over tasks |
| 7 | `bootstrap_cluster` | cluster bootstrap over problems |
| 8 | `tie_break` | random tie-breaks inside baselines |
| 9 | `dev_folds` | problem-grouped folds inside the development split (`dev_folds`) |
| 10 | `route_mixture` | per-task draw of a mixed lookup route (`baselines/lookup.py`) |
| 11 | `label_shuffle` | shuffled-label check: model permutation per training task (`baselines/run.py`) |
| 13 | `s3_power_resample` | S3.7 power check: resampling development problems and their folds (`experiments/s3_power.py`; S3 spec D10 (c)) |
| 21 | `s4_probe_draw` | S4 router v2 calibration probes per training group (`core/exploration.py`; S4 spec §4.1, §7) |
| 23 | `s4_sim` | S4.3–S4.5 simulated data in unit tests (`tests/router/test_core_{ability,difficulty,rescue}.py`; S4 spec §6, §7) |
| 31 | `s5_s51_probes` | S5.1 probe draws (`experiments/s5_s51.py`; S5 spec §4, §12.4) |
| 32 | `s5_e1_random` | E1 arm A1 probes (`experiments/s5_e1.py`; S5 spec §5, §12.3) |
| 33 | `s5_e1_stratified` | E1 arm A2 probes (`experiments/s5_e1.py`; S5 spec §5, §12.3) |
| 34 | `s5_e1_variant` | E1 one task per problem (`experiments/s5_e1.py`; S0.5, S5 spec §5, §12.3) |
| 35 | `s5_e3_noise` | E3 simulated verifier noise (`experiments/s5_e3.py`; S5 spec §8, §13.4) |
| 36 | `s5_s51_sim` | S5.1 σ_γ simulation (`experiments/s5_s51.py`; S5 spec §4, §12.4) |
| 40 | `s7_e1_random` | S7 E1 arm A1 probes (S5.5 spec §5; S5 counterpart 32) |
| 41 | `s7_e1_stratified` | S7 E1 arm A2 probes (S5.5 spec §5; S5 counterpart 33) |
| 42 | `s7_e1_variant` | S7 E1 one task per problem (S5.5 spec §5; S5 counterpart 34) |
| 43 | `s7_probe_draw` | S7 E1 arm A3 calibration probes (S5.5 spec §5; S5 counterpart 21) |
| 44 | `s7_e3_noise` | S7 E3 simulated verifier noise (S5.5 spec §5; S5 counterpart 35) |
| 45 | `s7_label_shuffle` | S7 one-sided shuffled-label check on evaluation scores (S5.5 spec §5; S5 counterpart 11) |
| 46 | `s7_select_boot` | SR2's inner cluster bootstrap, keyed by outer fold, and K5 (d) (`sim/selection.py`; S5.5 spec §9.5, §9.6) |
| 50 | `s6_test_split` | S6.3 hidden/visible test split, keyed by task index (`live/testsplit.py`; S6 spec §3) |
| 51 | `s6_pilot_tasks` | S6 pilot task draw, keyed by category index (`experiments/s6_live.py`; S6 spec §6.1, §10.3) |
| 52 | `s6_dp3_boot` | DP3 cluster bootstrap over the S6 pilot tasks, key 0 (`live/dp3.py`; S6 spec §7, §10.7) |
| 12, 14-99 | unassigned | add a row here before using one; 12 and 14-19 are reserved for S3 |

A seed is the fold assignment plus the stream order plus the probe draw (S0.8); `GATE_SEED` (0) is
the one gates use, and the other four are reported next to it, never averaged into a gate (R12).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from router.data import splits as splits_mod
from router.settings import (AT_THRESHOLD_MARGIN, CI_LEVEL, GATE_SEED, N_BOOT, N_BOOT_GATE,
                             N_FOLDS, N_INNER_FOLDS, N_SEEDS, REPO_ROOT)

# ----------------------------------------------------------------------------------- stream ids
STREAM_IDS = {
    "stream_order": 2,
    "probe_draw": 3,
    "verifier_noise": 4,
    "random_baseline": 5,
    "bootstrap_task": 6,
    "bootstrap_cluster": 7,
    "tie_break": 8,
    "dev_folds": 9,
    "route_mixture": 10,
    "label_shuffle": 11,
    "s3_power_resample": 13,
    "s4_probe_draw": 21,        # S4 router v2 calibration probes (docs/research/S4_spec.md §4.1, §7)
    "s4_sim": 23,               # S4.3-S4.5 simulated data in unit tests (S4 spec §6, §7)
    "s5_s51_probes": 31,        # S5.1 probe draws (docs/research/S5_spec.md §4, §12.4)
    "s5_e1_random": 32,         # E1 arm A1 probes (S5 spec §5, §12.3)
    "s5_e1_stratified": 33,     # E1 arm A2 probes (S5 spec §5, §12.3)
    "s5_e1_variant": 34,        # E1 one task per problem (S0.5; S5 spec §5, §12.3)
    "s5_e3_noise": 35,          # E3 simulated verifier noise (S5 spec §8, §13.4)
    "s5_s51_sim": 36,           # S5.1 sigma_gamma simulation (S5 spec §4, §12.4)
    "s7_e1_random": 40,         # S7 E1 arm A1 probes (S5.5 spec §5)
    "s7_e1_stratified": 41,     # S7 E1 arm A2 probes (S5.5 spec §5)
    "s7_e1_variant": 42,        # S7 E1 one task per problem (S5.5 spec §5)
    "s7_probe_draw": 43,        # S7 E1 arm A3 calibration probes (S5.5 spec §5)
    "s7_e3_noise": 44,          # S7 E3 simulated verifier noise (S5.5 spec §5)
    "s7_label_shuffle": 45,     # S7 shuffled-label check on evaluation scores (S5.5 spec §5)
    "s7_select_boot": 46,       # SR2's inner bootstrap and K5 (d) (S5.5 spec §9.5, §9.6)
    "s6_test_split": 50,        # S6.3 hidden/visible test split (S6 spec §3.1); S6 uses 50-59
    "s6_pilot_tasks": 51,       # S6 pilot task draw (S6 spec §6.1, §10.3)
    "s6_dp3_boot": 52,          # DP3 bootstrap over the S6 pilot tasks (S6 spec §7, §10.7)
}
STREAM_ID_MIN, STREAM_ID_MAX = 2, 99
SEEDS = tuple(range(N_SEEDS))


def rng(seed: int, stream: str | int, *key: int) -> np.random.Generator:
    """The generator for one named stream under one seed: `SeedSequence([seed, stream_id])`, or
    `SeedSequence([seed, stream_id, *key])` when a key is given (S5.5 spec §9.5: SR2 keys its
    bootstrap by outer fold). Without a key every existing stream is unchanged."""
    sid = STREAM_IDS[stream] if isinstance(stream, str) else int(stream)
    if not STREAM_ID_MIN <= sid <= STREAM_ID_MAX:
        raise ValueError(f"stream id {sid} is outside S2's range {STREAM_ID_MIN}-{STREAM_ID_MAX}")
    if any(int(k) < 0 for k in key):
        raise ValueError(f"stream keys are non-negative integers, got {key}")
    return np.random.default_rng(np.random.SeedSequence([int(seed), sid, *(int(k) for k in key)]))


# ------------------------------------------------------------------------------------ bootstrap
Statistic = Callable[[pd.DataFrame, np.ndarray], float]


@dataclass(frozen=True)
class Interval:
    """A point estimate with its percentile bootstrap CI."""
    point: float
    lo: float
    hi: float
    level: float
    n_boot: int
    unit: str            # "task" or "problem"
    n_units: int
    n_rows: int
    seed: int
    draws: np.ndarray = field(repr=False, compare=False)


def bootstrap(frame: pd.DataFrame, statistic: Statistic, *, clusters: pd.Series | None = None,
              n_boot: int = N_BOOT, seed: int = GATE_SEED, level: float = CI_LEVEL) -> Interval:
    """Percentile bootstrap of `statistic(frame, weights)`.

    Each resample draws units with replacement and gives every row the number of times its unit was
    drawn as its weight. With `clusters=None` the unit is the row (the paired bootstrap over tasks,
    stream `bootstrap_task`); otherwise it is the row's cluster, e.g. its `problem_id` (the cluster
    bootstrap over problems, stream `bootstrap_cluster`, the one the gates use). Put both arms of a
    comparison in `frame` so they share every resample (paired). Drop the complete case before
    calling and report the counts dropped (S0.11, O2).
    """
    n = len(frame)
    if n == 0:
        raise ValueError("empty frame")
    if clusters is None:
        codes, unit, stream = np.arange(n), "task", "bootstrap_task"
    else:
        c = clusters.reindex(frame.index)
        if c.isna().any():
            raise ValueError(f"{int(c.isna().sum())} rows have no cluster")
        codes, _ = pd.factorize(c)
        unit, stream = "problem", "bootstrap_cluster"
    k = int(codes.max()) + 1
    g = rng(seed, stream)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        counts = np.bincount(g.integers(0, k, k), minlength=k)
        draws[b] = statistic(frame, counts[codes].astype(float))
    tail = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(draws, [tail, 100 - tail])
    return Interval(float(statistic(frame, np.ones(n))), float(lo), float(hi), level, n_boot, unit,
                    k, n, seed, draws)


def gate_interval(frame: pd.DataFrame, statistic: Statistic, clusters: pd.Series) -> Interval:
    """The interval every gate reads (S0.3, S0.8, O4, O5): the cluster bootstrap over problems,
    `N_BOOT_GATE` resamples, `GATE_SEED`. No task bootstrap, no other resample count or seed."""
    if clusters is None:
        raise ValueError("gate intervals use the cluster bootstrap over problems (S0.8)")
    return bootstrap(frame, statistic, clusters=clusters, n_boot=N_BOOT_GATE, seed=GATE_SEED)


def rate(col: str, scale: float = 100.0) -> Statistic:
    """Weighted mean of one column, in points by default (e.g. the acceptance rate)."""
    return lambda f, w: scale * float(np.sum(w * f[col].to_numpy(float)) / np.sum(w))


def mean_diff(a: str, b: str, scale: float = 100.0) -> Statistic:
    """Paired difference of two weighted means, a - b, in points (e.g. an acceptance gap)."""
    return lambda f, w: scale * float(
        np.sum(w * (f[a].to_numpy(float) - f[b].to_numpy(float))) / np.sum(w))


def saving_pct(cost: str, base_cost: str) -> Statistic:
    """Cost saving of `cost` against `base_cost`, percent, on resampled totals:
    100 * (1 - sum(w * cost) / sum(w * base_cost)). Never a mean of per-task ratios."""
    return lambda f, w: 100.0 * (1.0 - float(np.sum(w * f[cost].to_numpy(float)))
                                 / float(np.sum(w * f[base_cost].to_numpy(float))))


# ---------------------------------------------------------------------------------------- seeds
def across_seeds(fn: Callable[[int], Interval], seeds: Sequence[int] = SEEDS,
                 gate_seed: int = GATE_SEED) -> pd.DataFrame:
    """One row per seed (point, CI, gate flag). The gate reads the `gate` row only (R12); the
    other rows are reported next to it, and their mean is never a gate quantity."""
    rows = []
    for s in seeds:
        iv = fn(s)
        rows.append({"seed": s, "gate": s == gate_seed, "point": iv.point, "lo": iv.lo,
                     "hi": iv.hi, "unit": iv.unit, "n_units": iv.n_units})
    if gate_seed not in seeds:
        raise ValueError("the gate seed must be among the seeds")
    return pd.DataFrame(rows).set_index("seed")


CLEARS, AT_THRESHOLD, DOES_NOT_CLEAR = "clears", "at the threshold", "does not clear"


def threshold_label(points: Mapping[int, float], gate_lower: float, threshold: float, *,
                    strict: bool = False, gate_seed: int = GATE_SEED,
                    margin: float = AT_THRESHOLD_MARGIN) -> str:
    """S0.8 reporting label for a quantity whose larger values are better.

    The gate seed's point estimate clears `threshold` (strictly when `strict`). It is labelled
    "at the threshold" when another seed's point is at or below the threshold, when the gate
    seed's CI lower bound is at or below it, or when the margin is under `margin` points
    (percentage points for savings). A label only: it never changes a verdict (O12).
    """
    p = points[gate_seed]
    if not (p > threshold if strict else p >= threshold):
        return DOES_NOT_CLEAR
    others = [v for s, v in points.items() if s != gate_seed]
    if any(v <= threshold for v in others) or gate_lower <= threshold or p - threshold < margin:
        return AT_THRESHOLD
    return CLEARS


# ------------------------------------------------------------------------- nested cross-fitting
class Fitted(Protocol):
    def score(self, tasks: pd.Index) -> pd.DataFrame:
        """One row per task in `tasks` (index = task id): whatever the selection rule and the
        metrics need. Must not refit."""


class Candidate(Protocol):
    name: str

    def fit(self, train_tasks: pd.Index) -> Fitted:
        """Fit on `train_tasks` only."""


SelectionRule = Callable[[Mapping[str, pd.DataFrame]], str]


@dataclass
class CrossFitResult:
    scores: pd.DataFrame            # one row per scored task: outer_fold, candidate, then score columns
    selected: dict[int, str]        # outer fold -> chosen candidate name
    fits: list[dict]                # every fit: stage, outer_fold, inner_fold, candidate, problem sets
    seed: int
    candidates: tuple[str, ...]
    frozen_tag: str | None
    selection: dict[int, dict] = field(default_factory=dict)   # outer fold -> the rule's record
    reference_scores: pd.DataFrame | None = None   # the references' outer scores (outer_fold, reference)
    dev: bool = False                # outer folds from `dev_folds` (the S7.1 dry run, S5.5 spec §9.5)


class EvaluationPopulationRefused(PermissionError):
    """Raised when the driver is asked to score the committed evaluation population without the
    frozen candidate list and its git tag (S0.6, S0.7, R14)."""


def committed_eval_problems() -> set[str]:
    """Problem ids in the committed evaluation population (`splits.csv`, split == eval)."""
    s = splits_mod.load_splits()
    return set(s.loc[s.split == splits_mod.EVAL, "problem_id"])


def touches_evaluation_population(task_ids, problems: pd.DataFrame) -> bool:
    """True when any task maps, through the committed `problems.csv` or through `problems`, to a
    problem in the committed evaluation population. Keyed on the committed files, so a substitute
    split table cannot hide a real evaluation task."""
    ev = committed_eval_problems()
    tasks = set(task_ids)
    committed = splits_mod.load_problems()
    via_committed = committed.loc[committed.task_id.isin(tasks), "problem_id"]
    via_given = problems.loc[problems.task_id.isin(tasks), "problem_id"]
    return bool(set(via_committed) & ev or set(via_given) & ev)


def _tag_resolves(tag: str) -> bool:
    r = subprocess.run(["/usr/bin/git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"],
                       cwd=REPO_ROOT, capture_output=True, text=True)
    return r.returncode == 0


def cross_fit(task_ids, candidates: Sequence[Candidate], select: SelectionRule, *,
              seed: int = GATE_SEED, problems: pd.DataFrame | None = None,
              splits: pd.DataFrame | None = None, frozen: bool = False,
              tag: str | None = None, references: Sequence[Candidate] | None = None,
              dev: bool = False) -> CrossFitResult:
    """Nested cross-fitting (S0.6, O7) over the tasks `task_ids`, under fold seed `seed`.

    For each outer fold k: the inner folds are the other `N_FOLDS - 1` outer folds. Each candidate
    is fitted on three of them and scored on the fourth, for each of the four; `select` sees every
    candidate's inner scores and names one; that candidate is refitted on all four and scores fold
    k once. Fold k plays no part in choosing or fitting its configuration.

    `problems` and `splits` default to the committed `problems.csv` and `splits.csv`; tests pass toy
    tables. `splits.r13_violations` runs first and any violation stops the run. The driver refuses
    tasks of the committed evaluation population unless `frozen=True` and `tag` names a git tag
    that exists (the frozen candidate list and selection rule, S0.6). S2 never passes them.

    S5.5 spec §9.5:
    - `references` (e.g. the best single model and CellBest-pred) are fitted and scored on the same
      inner folds as the candidates and refitted on the four outer training folds; they are never
      selectable. With references the rule is called as `select(inner, refs_inner, info)`, where
      `info` holds `seed`, `outer_fold` and `problems` (task -> problem id of the inner tasks).
      A rule may return a name or (name, record); records are kept per outer fold.
    - `dev=True` is the S7.1 dry run on the development split: the outer folds are
      `dev_folds(task_ids, seed)`, which refuses every evaluation task whatever `frozen` and `tag`
      say. `frozen` and `tag` are not accepted with it.
    """
    problems = splits_mod.load_problems() if problems is None else problems
    splits = splits_mod.load_splits() if splits is None else splits
    task_ids = pd.Index(task_ids)
    if task_ids.has_duplicates:
        raise ValueError("duplicate task ids")
    if dev:
        if frozen or tag:
            raise ValueError("the development dry run takes no frozen tag")
        return _cross_fit_core(task_ids, candidates, select, seed=seed, problems=problems,
                               splits=splits, references=references, dev=True, tag=None)
    if touches_evaluation_population(task_ids, problems):
        if not frozen or not tag:
            raise EvaluationPopulationRefused(
                "these tasks are in the committed evaluation population; pass frozen=True and the "
                "git tag of the frozen candidate list (S0.6, R14)")
        if not _tag_resolves(tag):
            raise EvaluationPopulationRefused(f"git tag {tag!r} does not exist")
    return _cross_fit_core(task_ids, candidates, select, seed=seed, problems=problems,
                           splits=splits, references=references, dev=False,
                           tag=tag if frozen else None)


def _cross_fit_core(task_ids, candidates, select, *, seed, problems, splits, references, dev,
                    tag) -> CrossFitResult:
    viol = splits_mod.r13_violations(problems, splits)
    if viol:
        raise ValueError(f"R13 violations in the split tables: {viol[:3]} ...")

    t = splits_mod.task_splits(problems, splits).set_index("task_id")
    missing = task_ids.difference(t.index)
    if len(missing):
        raise KeyError(f"{len(missing)} tasks are not in the problems table, e.g. {list(missing[:3])}")
    t = t.loc[task_ids]
    if dev:
        fold = dev_folds(task_ids, seed, problems=problems, splits=splits).astype(int)
    else:
        col = splits_mod.fold_column(seed)
        if (t.split != splits_mod.EVAL).any() or t[col].isna().any():
            raise ValueError("every task must have an outer fold (split == eval) under this seed")
        fold = t[col].astype(int)
    problem = t["problem_id"]
    folds = sorted(fold.unique())
    if folds != list(range(N_FOLDS)):
        raise ValueError(f"expected outer folds 0..{N_FOLDS - 1}, got {folds}")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names) or not names:
        raise ValueError("candidate names must be unique and non-empty")
    by_name = dict(zip(names, candidates))
    references = list(references or [])
    ref_names = [r.name for r in references]
    if len(set(ref_names)) != len(ref_names) or set(ref_names) & set(names):
        raise ValueError("reference names must be unique and distinct from the candidates")

    fits: list[dict] = []

    def fit_and_score(cand, train_mask, test_mask, stage, k, j, reference=False):
        train, test = task_ids[train_mask], task_ids[test_mask]
        train_p, test_p = set(problem[train_mask]), set(problem[test_mask])
        if train_p & test_p:
            raise AssertionError("a problem is on both sides of a fit")
        res = cand.fit(train).score(test)
        if not res.index.sort_values().equals(test.sort_values()):
            raise ValueError(f"candidate {cand.name} must score exactly the tasks it is given")
        rec = {"stage": stage, "outer_fold": k, "inner_fold": j, "candidate": cand.name,
               "train_problems": frozenset(train_p), "scored_problems": frozenset(test_p)}
        if reference:
            rec["reference"] = True
        fits.append(rec)
        return res.loc[test]

    def inner_scores(cands, k, rest, reference=False):
        out = {}
        for cand in cands:
            parts = []
            for j in rest:
                train = np.isin(f, [x for x in rest if x != j])
                parts.append(fit_and_score(cand, train, f == j, "inner", k, j, reference))
            out[cand.name] = pd.concat(parts)
        return out

    out, ref_out, selected, records = [], [], {}, {}
    f = fold.to_numpy()
    for k in folds:
        rest = [x for x in folds if x != k]
        if len(rest) != N_INNER_FOLDS:
            raise ValueError("inner folds must be the other outer folds (O7)")
        inner = inner_scores(candidates, k, rest)
        if references:
            refs_inner = inner_scores(references, k, rest, reference=True)
            inner_tasks = task_ids[np.isin(f, rest)]
            info = {"seed": seed, "outer_fold": int(k), "problems": problem.loc[inner_tasks]}
            got = select(inner, refs_inner, info)
        else:
            got = select(inner)
        chosen, record = got if isinstance(got, tuple) else (got, None)
        if chosen not in by_name:
            raise ValueError(f"selection rule returned unknown candidate {chosen!r}")
        selected[k] = chosen
        if record is not None:
            records[k] = record
        res = fit_and_score(by_name[chosen], np.isin(f, rest), f == k, "outer", k, None)
        out.append(res.assign(outer_fold=k, candidate=chosen))
        for r in references:
            rr = fit_and_score(r, np.isin(f, rest), f == k, "outer", k, None, reference=True)
            ref_out.append(rr.assign(outer_fold=k, reference=r.name))
    scores = pd.concat(out)
    scores = scores[["outer_fold", "candidate"] + [c for c in scores.columns
                                                    if c not in ("outer_fold", "candidate")]]
    refs = None
    if ref_out:
        refs = pd.concat(ref_out)
        refs = refs[["outer_fold", "reference"] + [c for c in refs.columns
                                                   if c not in ("outer_fold", "reference")]]
    return CrossFitResult(scores, selected, fits, seed, tuple(names), tag, records, refs, dev)


# ------------------------------------------------------- DP1a: the fit-free evaluation path (D3)
EVALUATION_PATH = "S3 spec D3 whitelist"
DP1A_VIEW = "filtered"


class RouteRefused(PermissionError):
    """Raised when the DP1a path is handed anything but its own fit-free routes (S3 spec D3)."""


def _fit_free_routes() -> dict:
    """The two fitted fit-free routes of DP1a, built here and nowhere else (S3 spec D3 (a)). The
    oracle needs no fit and is computed from the outcomes."""
    from router.baselines.lookup import GroupBest
    from router.baselines.static import BestSingle
    return {"best_single": BestSingle(), "dimension_best": GroupBest("dimension")}


def check_fit_free_routes(routes: Mapping[str, object]) -> None:
    """Class identity and default settings, never names (a router can call itself anything)."""
    from router.baselines.lookup import GroupBest
    from router.baselines.static import BestSingle
    if set(routes) != {"best_single", "dimension_best"}:
        raise RouteRefused(f"the DP1a path runs exactly two fitted routes, got {sorted(routes)}")
    b, d = routes["best_single"], routes["dimension_best"]
    if type(b) is not BestSingle or b != BestSingle():
        raise RouteRefused(f"not the default BestSingle: {b!r}")
    if type(d) is not GroupBest or d != GroupBest("dimension"):
        raise RouteRefused(f"not the default DimensionBest (GroupBest('dimension')): {d!r}")


@dataclass
class HeadroomResult:
    tasks: pd.DataFrame          # one row per scored task: group, problem_id, the three routes' outcomes
    fits: list[dict]             # one per group: training and scored problems, the fitted tables
    record: dict                 # the evaluation-population path record (S3 spec D3)


def fit_free_headroom(seed: int, *, cruxeval_lenient: bool = False,
                      empty_unavailable: bool = False, all_tasks: bool = False) -> HeadroomResult:
    """DP1a's evaluation-population path (S3 spec D1 (i), D2, D3 (a) with (α)).

    Closed by design: no argument takes a view, a matrix, a router or a candidate. It builds the
    `filtered` view itself (the only view whose evaluation tasks it reads), splits its tasks into
    the six committed groups (the development split, and S1.6's five outer folds `fold_seed{seed}`)
    and scores each group with BestSingle and DimensionBest fitted on the other five groups, plus
    the oracle (any available model succeeds). Plain group-wise cross-fitting: nothing is selected.
    `cross_fit` is unchanged and still refuses evaluation tasks without a tag.

    Flags (sensitivities, S3 spec §1): CRUXEval >= 0.8 counts as success when scoring (tables are
    chosen under S0.1, as `run_dev` does); empty `response_matrix.json` cells unavailable; every
    task instead of the complete case (a dispatch to an unavailable model gives up). The result
    also carries the chosen model's released score per task, for the mean-score sensitivity (O10).
    """
    from router.baselines.common import Context, success
    from router.data import audit
    from router.data.schema import EMPTY_RESPONSE
    from router.sim.metrics import task_outcomes
    from router.sim.stream import ReplayView, replay
    from router.sim.verifier import ReplayVerifier

    routes = _fit_free_routes()
    check_fit_free_routes(routes)
    problems = splits_mod.load_problems()
    splits = splits_mod.load_splits()
    viol = splits_mod.r13_violations(problems, splits)
    if viol:
        raise ValueError(f"R13 violations in the split tables: {viol[:3]} ...")

    release = audit.load_release()
    m = audit.build_views(release)[DP1A_VIEW]
    want = audit.load_artefacts()["views"]["headline"]["task_ids_sha256"]
    if audit._sha(m.tasks) != want:
        raise RouteRefused("the DP1a path reads the filtered view only (S3 spec D3 (α))")
    if empty_unavailable:
        st = audit.response_stats()
        keys = {audit.response_key(x): x for x in m.models}
        st = st[st.is_empty & st.key.isin(set(keys))]
        m = m.mark_unavailable([(t, keys[k]) for t, k in zip(st.task_id, st.key)], EMPTY_RESPONSE)
    if not all_tasks:
        m = m.subset(list(m.tasks[m.available.astype(bool).all(axis=1).to_numpy()]))

    t = splits_mod.task_splits(problems, splits).set_index("task_id").loc[list(m.tasks)]
    col = splits_mod.fold_column(seed)
    group = pd.Series(np.where(t.split == splits_mod.DEV, "dev",
                               "fold" + t[col].fillna(-1).astype(int).astype(str)), index=t.index)
    if (group == "fold-1").any():
        raise ValueError("an evaluation task has no outer fold under this seed")
    names = ["dev"] + [f"fold{k}" for k in range(N_FOLDS)]
    if sorted(group.unique()) != sorted(names):
        raise ValueError(f"expected six groups {names}, got {sorted(group.unique())}")

    verifier = ReplayVerifier.from_x13()
    ctx = Context(verifier, seed=seed)
    ok_all = success(m, cruxeval_lenient)
    av = m.available.astype(bool)
    rows, fits = [], []
    for g in names:
        test_ids = list(group.index[group == g])
        train_ids = list(group.index[group != g])
        train_p, test_p = set(t.problem_id.loc[train_ids]), set(t.problem_id.loc[test_ids])
        if train_p & test_p:
            raise AssertionError("a problem is on both sides of a fit")
        train, test = m.subset(train_ids), m.subset(test_ids)
        out = {}
        fit_rec = {"group": g, "n_train": len(train_ids), "n_scored": len(test_ids),
                   "train_problems": frozenset(train_p), "scored_problems": frozenset(test_p)}
        for key, route in routes.items():
            router = route.fit(train, ctx)
            res = replay(router, ReplayView.from_matrix(test), verifier, seed=seed)
            o = task_outcomes(res, test, cruxeval_lenient=cruxeval_lenient)
            chosen = o.final_model.where(o.action == "accept")
            score = [float(m.score.at[i, c]) if isinstance(c, str) else 0.0
                     for i, c in zip(o.index, chosen)]
            out[key] = pd.DataFrame({f"{key}_accepted": o["accepted"].astype(bool),
                                     f"{key}_model": chosen, f"{key}_score": score}, index=o.index)
            fit_rec[key] = getattr(router, "table", None) or getattr(router, "chosen", None)
        fits.append(fit_rec)
        sc = m.score.loc[test_ids].where(av.loc[test_ids])
        orc = pd.DataFrame({"oracle_accepted": ok_all.loc[test_ids].any(axis=1),
                            "oracle_score": sc.max(axis=1).fillna(0.0)}, index=test_ids)
        rows.append(pd.concat([out["best_single"], out["dimension_best"], orc], axis=1)
                    .assign(group=g, problem_id=t.problem_id.loc[test_ids]))
    tasks = pd.concat(rows).loc[list(m.tasks)]
    n_eval = int((group != "dev").sum())
    record = {"evaluation_population_path": EVALUATION_PATH, "view": DP1A_VIEW,
              "routes": {k: f"{type(v).__module__}.{type(v).__qualname__}" for k, v in routes.items()}
              | {"oracle": "any available model succeeds (computed, not fitted)"},
              "groups": names, "fold_column": col, "seed": seed,
              "n_tasks": len(tasks), "n_evaluation_tasks_read": n_eval,
              "n_development_tasks": int((group == "dev").sum()),
              "cruxeval_lenient": cruxeval_lenient, "empty_unavailable": empty_unavailable,
              "all_tasks": all_tasks}
    return HeadroomResult(tasks, fits, record)


# ---------------------------------------------------------------------- development-split folds
def dev_folds(task_ids, seed: int, n_folds: int = N_FOLDS, *, problems: pd.DataFrame | None = None,
              splits: pd.DataFrame | None = None) -> pd.Series:
    """Problem-grouped folds inside the development split: task id -> fold 0..n_folds-1.

    The development split has no outer folds (S0.6); these are drawn here, from stream
    `dev_folds`, over the sorted problem ids of `task_ids`, round-robin after a seeded
    permutation, so every problem sits in one fold. Every task must be in the development split:
    a task of the evaluation population is refused (R14), and `splits.r13_violations` runs first.
    """
    problems = splits_mod.load_problems() if problems is None else problems
    splits = splits_mod.load_splits() if splits is None else splits
    task_ids = pd.Index(task_ids)
    if task_ids.has_duplicates:
        raise ValueError("duplicate task ids")
    if touches_evaluation_population(task_ids, problems):
        raise EvaluationPopulationRefused("dev_folds takes development-split tasks only (R14)")
    viol = splits_mod.r13_violations(problems, splits)
    if viol:
        raise ValueError(f"R13 violations in the split tables: {viol[:3]} ...")
    t = splits_mod.task_splits(problems, splits).set_index("task_id")
    missing = task_ids.difference(t.index)
    if len(missing):
        raise KeyError(f"{len(missing)} tasks are not in the problems table, e.g. {list(missing[:3])}")
    t = t.loc[task_ids]
    if (t.split != splits_mod.DEV).any():
        raise ValueError("dev_folds takes development-split tasks only")
    probs = np.array(sorted(t.problem_id.unique()))
    if len(probs) < n_folds:
        raise ValueError(f"{len(probs)} problems cannot fill {n_folds} folds")
    perm = probs[rng(seed, "dev_folds").permutation(len(probs))]
    fold_of = {p: i % n_folds for i, p in enumerate(perm)}
    return pd.Series([fold_of[p] for p in t.problem_id], index=task_ids, name="dev_fold")
