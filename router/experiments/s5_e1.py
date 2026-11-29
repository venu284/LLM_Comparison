"""E1 (S5.2): onboarding arms against k-matched DimensionBest on the k grid (docs/research/S5_spec.md
§5, §6, §12.3; CLAIMS S0.5 with A5, A6, A7; S0.13; R8).

Per population (headline, sensitivity, all-eligible development splits, complete case, P1 (b)),
seed 0-4 (`stats.dev_folds`), held-out model M (every model in turn, never pooled) and pairing
(`gt_probes`, `verifier`):
- **Scored stream:** one task per problem (S0.5), the variant drawn per seed (stream 34), shared by
  every model, arm, k, pairing, posterior and comparator; training uses every task of the other
  folds.
- **A0:** router v1 without M (k = 0).
- **A1 / A2:** k calibration probes (k in `DP2_K_GRID`) from the training tasks where M is
  available, without S0.13's per-group cap (A6): A1 the first k of one permutation (stream 32), A2
  stratified by (training group, difficulty tercile of the v3 fit's b) (stream 33). The same probes go
  to the v2 posterior (`RouterV2(..., noise=N6, probe_set, frozen=True)`), the v3 posterior
  (`RouterV3(..., probe_set, frozen=True)`) and k-matched DimensionBest given the same probe tasks
  and labels (`KMatchedGiven`, E1 (a)). The posterior is fixed after the probes. Grid k = the probe
  count; A5's count (probes plus routed calls to M) is reported as `k_a5_*`.
- **A3:** v2 and v3 in-stream as built (N6 rates, S0.13's limits, stream 21), once per cap in the
  grid, labelled by the cap, at their realised k per fold; each matched by k-matched DimensionBest at
  its own realised k per fold with A5's label mix (`s4_v2.KMatchedAtV2K`, its own draw).
Per row: acceptance and cost of each router, the comparator(s) and A0; v3 against v2 (paired, with
the tasks whose decision differs), v3 and v2 against the comparator and against A0 (gap, saving;
paired cluster-bootstrap CIs on the gate seed: 2,000 resamples on the headline `gt_probes` rows,
the DP2 population and pairing, 1,000 elsewhere); break-even lengths against A0; whether k is
reached (every fold has at least k training tasks where M is available).

Development figures, not results. DP2 is computed from these rows by `s5_dp2.py` (spec §6).

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_e1 <population>
Writes router/experiments/out/s5_e1_<population>.csv, s5_e1_<population>_a3_groups.csv and
s5_e1_<population>.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from router.baselines.common import Context, PlanRouter, direct, success, true_cells
from router.core.noise import N6
from router.core.policy import RouterV1, RouterV2
from router.core.v3 import RouterV3
from router.experiments.s4_v1 import POPULATIONS, inputs
from router.experiments.s4_v2 import KMatchedAtV2K
from router.settings import DP2_K_GRID, N_BOOT, N_BOOT_GATE, REPO_ROOT
from router.sim import metrics, stats
from router.sim.stream import ReplayView, replay
from router.sim.verifier import FAIL, PASS

OUT = REPO_ROOT / "router" / "experiments" / "out"
LABELS = ("gt_probes", "verifier")
DECISION = ["action", "final_model", "n_calls"]
DP2_POP, DP2_LABELS = "headline", "gt_probes"


# ----------------------------------------------------------------------- the scored stream
def one_task_per_problem(tasks, problems: pd.Series, seed: int) -> pd.Index:
    """One task per problem (S0.5): problems in sorted order, the task drawn uniformly among the
    problem's tasks (sorted), stream 34."""
    g = stats.rng(seed, "s5_e1_variant")
    p = problems.reindex(list(tasks))
    out = []
    for prob in sorted(p.unique()):
        ts = sorted(p.index[(p == prob).to_numpy()])
        out.append(ts[int(g.integers(len(ts)))])
    return pd.Index(out)


def probe_rng(seed: int, fold: int, j: int, stream: str) -> np.random.Generator:
    """The generator of one (seed, fold, held-out model index) draw (spec §12.3)."""
    return stats.rng(1000 * seed + 10 * fold + j, stream)


def random_probes(train, M: str, gen: np.random.Generator) -> list:
    """A1: one permutation of the training tasks where M is available (the probes at k are its
    first k)."""
    pool = np.array(sorted(train.tasks[train.available[M].astype(bool).to_numpy()]))
    return list(pool[gen.permutation(len(pool))])


def even_split(k: int, n: int) -> list:
    return [k // n + (1 if i < k % n else 0) for i in range(n)]


def stratified_probes(train, M: str, b: pd.Series, k: int, gen: np.random.Generator) -> list:
    """A2: k split over the training groups (sorted; the first take the remainder) and within a
    group over its difficulty terciles (low to high); a stratum short of tasks passes its remainder
    to the next stratum (next band, then next group, wrapping)."""
    groups = true_cells(train)
    av = train.available[M].astype(bool)
    strata = []
    for g in sorted(groups.unique()):
        ts = [t for t in sorted(groups.index[(groups == g).to_numpy()]) if av[t]]
        if not ts:
            continue
        order = sorted(ts, key=lambda t: (b[t], t))
        strata.append([list(x) for x in np.array_split(order, 3)])
    perms = [[list(np.asarray(s)[gen.permutation(len(s))]) if len(s) else [] for s in bands]
             for bands in strata]
    flat = [band for bands in perms for band in bands]
    quota = []
    for share in even_split(k, len(strata)):
        quota += even_split(share, 3)
    taken = [0] * len(flat)
    carry = 0
    for i, s in enumerate(flat):
        want = quota[i] + carry
        taken[i] = min(want, len(s))
        carry = want - taken[i]
    i = 0
    while carry > 0 and any(taken[x] < len(flat[x]) for x in range(len(flat))):
        if taken[i] < len(flat[i]):
            taken[i] += 1
            carry -= 1
        i = (i + 1) % len(flat)
    return [t for s, n in zip(flat, taken) for t in s[:n]]


def as_probe_set(train, probes: list) -> dict:
    groups = true_cells(train)
    out: dict = {}
    for t in probes:
        out.setdefault(groups[t], []).append(t)
    return out


# ------------------------------------------------------------------------------ comparator
@dataclass
class KMatchedGiven:
    """k-matched DimensionBest given the arm's own probe tasks and labels (E1 (a), S0.5): every
    other model's table entries use all training tasks; the new model's per-dimension acceptance
    uses only the given probes (label 1 PASS, 0 FAIL; UNKNOWN given as None and dropped). Given more
    information: it reads the dimension."""
    new_model: str
    probes: list
    labels: dict                     # task -> 1.0, 0.0 or None
    probe_usd: float
    learned: bool = True
    more_information: tuple = ("dimension",)
    definition: str = "k-matched DimensionBest (S0.5) given the arm's probes and labels (E1 (a))"

    @property
    def name(self) -> str:
        return "dimension_best_kmatched_given"

    def fit(self, train, ctx):
        ok = success(train).astype(float)
        dims = train.dimension.astype(str)
        lab = pd.Series({t: v for t, v in self.labels.items() if v is not None}, dtype=float)
        others = [x for x in train.models if x != self.new_model]
        table = {}
        for d in sorted(dims.unique()):
            rows = dims.index[dims == d]
            acc = {x: ok.loc[rows, x].mean() for x in others}
            cst = {x: train.cost.loc[rows, x].mean() for x in others}
            pl = lab[dims.reindex(lab.index) == d]
            if len(pl):
                acc[self.new_model] = pl.mean()
                cst[self.new_model] = train.cost.loc[pl.index, self.new_model].mean()
            ms = list(acc)
            j = int(np.lexsort((np.arange(len(ms)), [cst[x] for x in ms], [-acc[x] for x in ms]))[0])
            table[d] = direct(ms[j])
        oacc = ok[others].mean().to_numpy()
        ocst = train.cost[others].mean().to_numpy()
        fallback = direct(others[int(np.lexsort((np.arange(len(others)), ocst, -oacc))[0])])
        router = PlanRouter(lambda h: table.get(h.info["dimension"], fallback), ("dimension",))
        router.table = {d: p.name for d, p in table.items()}
        router.n_probes = len(self.probes)
        router.probe_usd = float(self.probe_usd)
        return router


def probe_labels(train, M: str, probes: list, labels: str, verifier) -> dict:
    ok = success(train)[M]
    if labels == "gt_probes":
        return {t: float(bool(ok.at[t])) for t in probes}
    out = {}
    for t in probes:
        v = verifier.check(t, M).verdict
        out[t] = 1.0 if v == PASS else 0.0 if v == FAIL else None
    return out


# ---------------------------------------------------------------------------------- runner
def run_fold(router_or_fit, m, ctx, folds, f: int, scored: pd.Index, seed: int, *, M: str | None = None,
             fitted=None):
    """Fit on the other folds and replay only the selected tasks of fold f. Returns the task
    outcomes, the fit record and the calls to M (A5's count)."""
    tasks = pd.Index(folds.index)
    te_all = tasks[folds.to_numpy() == f]
    tr = tasks[folds.to_numpy() != f]
    te = te_all[te_all.isin(scored)]
    train, test = m.subset(list(tr)), m.subset(list(te))
    fctx = replace(ctx.for_fold(set(ctx.problem_of.reindex(te_all))), seed=seed)
    router = fitted if fitted is not None else router_or_fit.fit(train, fctx)
    content = None if ctx.content is None else ctx.content.reindex(test.tasks)
    res = replay(router, ReplayView.from_matrix(test, content), ctx.verifier, seed=seed)
    o = metrics.task_outcomes(res, test, probe_usd=float(getattr(router, "probe_usd", 0.0)),
                              n_probes=int(getattr(router, "n_probes", 0)))
    o["fold"] = int(f)
    calls_m = int((res.calls.model == M).sum()) if M is not None else 0
    rec = {"fold": int(f), "chosen": getattr(router, "chosen", None),
           "probe_usd": float(getattr(router, "probe_usd", 0.0)),
           "n_probes": int(getattr(router, "n_probes", 0)), "calls_to_m": calls_m}
    return o, rec, router


def concat(parts):
    o = pd.concat([p[0] for p in parts])
    o.attrs["fits"] = [p[1] for p in parts]
    return o


def boot(a: pd.DataFrame, b: pd.DataFrame, problems: pd.Series, n_boot: int) -> dict:
    f = metrics.paired_frame(a, b, ("x", "r"))
    cl = problems.reindex(f.index)
    gap = stats.bootstrap(f, stats.mean_diff("accepted_x", "accepted_r"), clusters=cl, n_boot=n_boot)
    sav = stats.bootstrap(f, stats.saving_pct("cost_x", "cost_r"), clusters=cl, n_boot=n_boot)
    return {"gap": (gap.point, gap.lo, gap.hi), "saving": (sav.point, sav.lo, sav.hi)}


def pair(r: dict, a, b, tag: str, problems, n_boot: int | None):
    f = metrics.paired_frame(a, b, ("x", "r"))
    one = np.ones(len(f))
    r[f"gap_{tag}"] = stats.mean_diff("accepted_x", "accepted_r")(f, one)
    r[f"saving_{tag}"] = stats.saving_pct("cost_x", "cost_r")(f, one)
    if n_boot:
        c = boot(a, b, problems, n_boot)
        r[f"gap_{tag}_lo"], r[f"gap_{tag}_hi"] = c["gap"][1:]
        r[f"saving_{tag}_lo"], r[f"saving_{tag}_hi"] = c["saving"][1:]


def n_differ(a, b) -> int:
    b = b.loc[a.index]
    return int((a[DECISION] != b[DECISION]).any(axis=1).sum())


def break_even(o, k0, onboard: float):
    n = len(o)
    per_task = (float(k0.cost_usd.sum()) - (float(o.cost_usd.sum()) - onboard)) / n
    return onboard / per_task if per_task > 0 else "none"


def summary(r: dict, tag: str, o):
    r[f"{tag}_acceptance"] = metrics.acceptance(o)
    r[f"{tag}_cost_musd_per_task"] = 1e3 * float(o.cost_usd.mean())


# ---------------------------------------------------------------------------------- the run
def run_population(pop: str):
    d = inputs()
    problems = d["problems"]
    m = d["mats"][pop]
    rows, groups_rows = [], []
    cache: dict = {}
    for seed in stats.SEEDS:
        gate = seed == stats.GATE_SEED
        ctx = Context(d["verifier"], content=d["content"], problem_of=problems, seed=seed)
        folds = stats.dev_folds(m.tasks, seed)
        fnums = sorted(int(x) for x in folds.unique())
        scored = one_task_per_problem(m.tasks, problems, seed)
        if problems.reindex(scored).duplicated().any():
            raise AssertionError("a problem repeats in the E1 stream (S0.5)")
        for j, M in enumerate(m.models):
            k0 = concat([run_fold(RouterV1(), m.without(M), ctx, folds, f, scored, seed) for f in fnums])
            n_avail = {f: int(m.subset(list(folds.index[folds != f])).available[M].astype(bool).sum())
                       for f in fnums}
            perms = {f: random_probes(m.subset(list(folds.index[folds != f])), M,
                                      probe_rng(seed, f, j, "s5_e1_random")) for f in fnums}
            for lab in LABELS:
                n_boot = (N_BOOT_GATE if (pop, lab) == (DP2_POP, DP2_LABELS) else N_BOOT) if gate else None
                base = {"population": pop, "seed": seed, "gate_seed": gate, "new_model": M,
                        "labels": lab}
                for arm in ("A1", "A2"):
                    for k in DP2_K_GRID:
                        r = {**base, "arm": arm, "k": k,
                             "k_reached": all(n_avail[f] >= k for f in fnums)}
                        parts = {"v2": [], "v3": [], "cmp": []}
                        for f in fnums:
                            train = m.subset(list(folds.index[folds != f]))
                            if arm == "A1":
                                probes = perms[f][:k]
                            else:
                                te_all = folds.index[folds == f]
                                fctx = ctx.for_fold(set(problems.reindex(te_all)))
                                b = pd.Series(RouterV3(M, cache=cache).parts(train.without(M), fctx)
                                              .params.b, index=list(train.tasks))
                                probes = stratified_probes(train, M, b, k,
                                                           probe_rng(seed, f, j, "s5_e1_stratified"))
                            ps = as_probe_set(train, probes)
                            v2 = RouterV2(M, lab, noise=N6, probe_set=ps, frozen=True)
                            v3 = RouterV3(M, lab, probe_set=ps, frozen=True, cache=cache)
                            o2 = run_fold(v2, m, ctx, folds, f, scored, seed, M=M)
                            o3 = run_fold(v3, m, ctx, folds, f, scored, seed, M=M)
                            cmp = KMatchedGiven(M, probes, probe_labels(train, M, probes, lab, ctx.verifier),
                                                o3[1]["probe_usd"])
                            oc = run_fold(cmp, m, ctx, folds, f, scored, seed, M=M)
                            parts["v2"].append(o2)
                            parts["v3"].append(o3)
                            parts["cmp"].append(oc)
                        o = {t: concat(p) for t, p in parts.items()}
                        r["n_probes"] = int(sum(x[1]["n_probes"] for x in parts["v3"]))
                        for t in ("v2", "v3", "cmp"):
                            summary(r, t, o[t])
                            r[f"k_a5_{t}"] = " ".join(str(x[1]["n_probes"] + x[1]["calls_to_m"])
                                                      for x in parts[t])
                        summary(r, "k0", k0)
                        pair(r, o["v3"], o["cmp"], "v3_vs_cmp", problems, n_boot)
                        pair(r, o["v2"], o["cmp"], "v2_vs_cmp", problems, n_boot)
                        pair(r, o["v3"], o["v2"], "v3_vs_v2", problems, n_boot)
                        pair(r, o["v3"], k0, "v3_vs_k0", problems, n_boot)
                        pair(r, o["v2"], k0, "v2_vs_k0", problems, n_boot)
                        r["n_tasks_decision_differs_v3_v2"] = n_differ(o["v3"], o["v2"])
                        onboard = sum(x[1]["probe_usd"] for x in parts["v3"])
                        r["break_even_tasks_v3"] = break_even(o["v3"], k0, onboard)
                        r["break_even_tasks_v2"] = break_even(o["v2"], k0, onboard)
                        rows.append(r)
                for cap in DP2_K_GRID:
                    r = {**base, "arm": "A3", "k": cap, "k_reached": True}
                    o = {}
                    for t, make in (("v2", lambda: RouterV2(M, lab, cap=cap, noise=N6)),
                                    ("v3", lambda: RouterV3(M, lab, cap=cap, cache=cache))):
                        parts = [run_fold(make(), m, ctx, folds, f, scored, seed, M=M) for f in fnums]
                        o[t] = concat(parts)
                        kf = {}
                        ngt = {}
                        for f, (_, rec, rt) in zip(fnums, parts):
                            gs = rec["chosen"]["groups"]
                            kf[f] = rec["n_probes"] + sum(g["k_explore"] + g["k_plan_verified"]
                                                          + g["k_plan_unverified"] for g in gs.values())
                            ngt[f] = rec["n_probes"]
                            for g, x in sorted(gs.items()):
                                groups_rows.append({**base, "cap": cap, "router": t, "fold": f,
                                                    "group": g, "state": x["state"],
                                                    "k_probe": x["k_probe"], "k_explore": x["k_explore"],
                                                    "k_plan_verified": x["k_plan_verified"],
                                                    "k_plan_unverified": x["k_plan_unverified"],
                                                    "k_at_end": x["k_at_end"]})
                        r[f"k_realised_{t}"] = " ".join(str(kf[f]) for f in fnums)
                        r[f"k_realised_{t}_mean"] = float(np.mean(list(kf.values())))
                        fp = {f: frozenset(problems.reindex(folds.index[folds == f])) for f in fnums}
                        kmap = {fp[f]: kf[f] for f in fnums}
                        gmap = {fp[f]: ngt[f] for f in fnums}
                        cm = KMatchedAtV2K(M, lab, kmap, gmap)
                        o[f"cmp_{t}"] = concat([run_fold(cm, m, ctx, folds, f, scored, seed, M=M)
                                                for f in fnums])
                        r[f"onboard_usd_{t}"] = sum(x[1]["probe_usd"] for x in parts)
                    for t in ("v2", "v3", "cmp_v2", "cmp_v3"):
                        summary(r, t, o[t])
                    summary(r, "k0", k0)
                    pair(r, o["v3"], o["cmp_v3"], "v3_vs_cmp", problems, n_boot)
                    pair(r, o["v2"], o["cmp_v2"], "v2_vs_cmp", problems, n_boot)
                    pair(r, o["v3"], o["v2"], "v3_vs_v2", problems, n_boot)
                    pair(r, o["v3"], k0, "v3_vs_k0", problems, n_boot)
                    pair(r, o["v2"], k0, "v2_vs_k0", problems, n_boot)
                    r["n_tasks_decision_differs_v3_v2"] = n_differ(o["v3"], o["v2"])
                    rows.append(r)
    res = {"spec": "docs/research/S5_spec.md §5, §12.3", "population": pop,
           "n_tasks": int(len(m.tasks)), "n_problems": int(problems.reindex(m.tasks).nunique()),
           "k_grid": list(DP2_K_GRID), "seeds": list(stats.SEEDS), "gate_seed": stats.GATE_SEED,
           "n_boot": N_BOOT, "n_boot_dp2": N_BOOT_GATE, "dp2_population": DP2_POP,
           "dp2_labels": DP2_LABELS, "n_v3_fits_cached": len(cache)}
    return res, pd.DataFrame(rows), pd.DataFrame(groups_rows)


def main(pop: str):
    if pop not in POPULATIONS:
        raise SystemExit(f"population must be one of {POPULATIONS}")
    res, rows, groups = run_population(pop)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.round(10).to_csv(OUT / f"s5_e1_{pop}.csv", index=False, lineterminator="\n")
    groups.round(10).to_csv(OUT / f"s5_e1_{pop}_a3_groups.csv", index=False, lineterminator="\n")
    (OUT / f"s5_e1_{pop}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "headline")
