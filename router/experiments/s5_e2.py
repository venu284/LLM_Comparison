"""S5 checkpoint 3: E2 (S5.3), cost at matched acceptance (docs/research/S5_spec.md §7, §13.1-§13.3;
rulings E3, E4 (a); the checkpoint 2 review's forced-ladder version).

Development figures on the headline development split (195 tasks, `s4_v1.inputs()`), all eight models
known (v2 and v3 equal v1 there). E2's claim-facing run is S7.1; no verdict is taken here.

Policies (each traced point is its own logged version):
- v1 and v1 accept over m in {0, 0.01, 0.02, 0.05, 0.10};
- v4 and v4 accept: the m trace at L = 2.0 and the L trace at m = 0.02 (8 distinct points each);
- v4 ladder and v4 ladder accept (§13.1): the L trace at m = 0.02;
- the ladder references given the truth (§13.2): perfect truncation (give up iff no later available
  rung succeeds under S0.1, the classifier's own label) and untruncated, both modes;
- every R2 baseline (`baselines.run.default_baselines`, S2's list), LinUCB and kNN with S2's
  embeddings (sha256-checked).

Matching (E4 (a), §13.3): per (run, seed, family, comparator), the family's cheapest point with
acceptance >= the comparator's (tolerance 1e-9 points), ties to the higher acceptance then the name;
"not matched" (and the highest-acceptance point) when none reaches it. Gate-seed CIs are paired
cluster bootstraps (1,000) conditional on the selected point.

Modes (run each as its own process; each writes its own files):
- `main`: seeds 0-4; per-point rows; matched rows (CIs on the gate seed); gate-seed S2 metrics;
  the ladder against its references; the released ACRouter on its 67 covered tasks; the one-sided
  shuffled-label check for v4 ladder, both modes.
- `lenient`: gate seed, fitted under S0.1 and scored with CRUXEval >= 0.8 counted as success.
- `price`: gate seed, each model's price x0.5 and x2 in turn (16 runs), in fitting and scoring.
- `verifier`: gate seed, verifier cost x10 and x100 (fitting and scoring).

- `ranges`: after `price`, the minimum and maximum of every reported number over the 16 price runs,
  from `s5_e2_price_{points,matched}.csv`.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_e2 {main|lenient|price|verifier|ranges}
Writes router/experiments/out/s5_e2_<mode>_*.csv (and s5_e2_main.json; `ranges` writes
s5_e2_price_ranges_{points,matched}.csv).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from router.baselines import embeddings
from router.baselines.acrouter import ReleasedACRouter, covered
from router.baselines.common import ACCEPT, ESCALATE, Context, success
from router.baselines.run import default_baselines, run_dev, shuffled_check_fails, shuffled_mean_interval
from router.core.policy import DEFAULT_MARGIN, RouterV1
from router.core.rescue import MAX_LOSS
from router.core.v4 import RouterV4
from router.experiments.s2_baselines import N_SHUFFLES, compare, row
from router.experiments.s4_v1 import inputs
from router.settings import N_BOOT, REPO_ROOT, VERIFIER_RUN_USD
from router.sim import metrics, stats
from router.sim.stream import ReplayView, replay, task_key

OUT = REPO_ROOT / "router" / "experiments" / "out"
POP = "headline"
MS = (0.0, 0.01, 0.02, 0.05, 0.10)
LS = (0.5, 1.0, 2.0, 4.0)
TOL = 1e-9
COMPARATORS = ("best_single", "cellbest_pred", "ruleA_escalate_pred", "dimension_best_cost_aware",
               "fixed_cascade_escalate", "zero_loss_pred", "zero_loss_true")
GATE_REFS = ("best_single", "cellbest_pred", "ruleA_escalate_pred", "fixed_cascade_escalate")
C2 = ("v4", "ruleA_escalate_pred")
PRICE_FACTORS = (0.5, 2.0)
VERIFIER_FACTORS = (10.0, 100.0)


# ---------------------------------------------------------------------------- the references
@dataclass
class LadderReference:
    """`router_v4_ladder` (m = 0.02, L = 2.0) with the classifier's give-up decision replaced (S5 spec
    §13.2): `perfect_truncation` gives up iff no later available rung succeeds under S0.1 (the
    classifier's label y); `untruncated` never gives up. Given the truth; a reference, not a
    router version."""
    mode: str
    kind: str
    truth: pd.DataFrame
    learned: bool = True
    more_information: tuple = ("truth",)

    @property
    def name(self) -> str:
        return f"ladder_{self.kind}" + ("_accept" if self.mode == ACCEPT else "")

    @property
    def definition(self) -> str:
        return f"S5 spec §13.2: router_v4_ladder with {self.kind.replace('_', ' ')} (given the truth)"

    def fit(self, train, ctx):
        r = RouterV4(self.mode, force_ladder=True).fit(train, ctx)
        if self.kind == "untruncated":
            r.give_up_rule = lambda t, later: False
        elif self.kind == "perfect_truncation":
            ok = self.truth
            tid = {task_key(t): t for t in ok.index}      # the handle carries the opaque key
            r.give_up_rule = lambda k, later: not any(bool(ok.at[tid[k], x]) for x in later)
        else:
            raise ValueError(self.kind)
        return r


# ------------------------------------------------------------------------------- the policies
def traced() -> list[tuple[str, dict, object]]:
    """(family, parameters, policy) for every traced point."""
    out = []
    for mode, fam in ((ESCALATE, "v1"), (ACCEPT, "v1_accept")):
        out += [(fam, {"m": m, "L": None}, RouterV1(mode=mode, margin=m)) for m in MS]
    pts = sorted({(m, MAX_LOSS) for m in MS} | {(DEFAULT_MARGIN, L) for L in LS})
    for mode, fam in ((ESCALATE, "v4"), (ACCEPT, "v4_accept")):
        out += [(fam, {"m": m, "L": L}, RouterV4(mode, margin=m, max_loss=L)) for m, L in pts]
    for mode, fam in ((ESCALATE, "v4_ladder"), (ACCEPT, "v4_ladder_accept")):
        out += [(fam, {"m": DEFAULT_MARGIN, "L": L}, RouterV4(mode, max_loss=L, force_ladder=True))
                for L in LS]
    return out


def all_policies(m, truth) -> list[tuple[str, dict, object]]:
    refs = [("reference", {"m": DEFAULT_MARGIN, "L": MAX_LOSS}, LadderReference(mode, kind, truth))
            for kind in ("perfect_truncation", "untruncated") for mode in (ESCALATE, ACCEPT)]
    base = [("baseline", {"m": None, "L": None}, b) for b in default_baselines(m.models)]
    out = traced() + refs + base
    names = [p.name for _, _, p in out]
    assert len(names) == len(set(names)), "policy names collide"
    return out


def scaled_price(m, model: str, factor: float):
    cost = m.cost.copy()
    cost[model] = cost[model] * factor
    return replace(m, cost=cost, name=f"{m.name}/price_{model}_x{factor:g}")


def context(d, seed: int, verifier_factor: float = 1.0) -> Context:
    return Context(d["verifier"], content=d["content"], problem_of=d["problems"], seed=seed,
                   embed=embeddings.embed, verifier_usd=VERIFIER_RUN_USD * verifier_factor)


def run_all(m, ctx, seed: int, pols, *, lenient: bool = False, verifier_scale: float = 1.0) -> dict:
    folds = stats.dev_folds(m.tasks, seed)
    return {p.name: run_dev(p, m, ctx, folds, seed=seed, cruxeval_lenient=lenient,
                            verifier_scale=verifier_scale) for _, _, p in pols}


# --------------------------------------------------------------------------------- the rows
DECISION = ["action", "final_model", "n_calls"]


def _v1_twin(p, par) -> str | None:
    """The v1 version in the same mode at the same m, for a v4 or v4 ladder point."""
    if not isinstance(p, RouterV4):
        return None
    return RouterV1(mode=p.mode, margin=par["m"]).name


def point_rows(run: str, seed: int, outs: dict, pols) -> list[dict]:
    rows = []
    for fam, par, p in pols:
        o = outs[p.name]
        twin = _v1_twin(p, par)
        differs = None
        if twin is not None and twin in outs:
            b = outs[twin].loc[o.index]
            differs = int((o[DECISION] != b[DECISION]).any(axis=1).sum())
        rows.append({"run": run, "seed": seed, "gate_seed": seed == stats.GATE_SEED, "policy": p.name,
                     "family": fam, "mode": getattr(p, "mode", None), "m": par["m"], "L": par["L"],
                     "given_more_information": ",".join(o.attrs.get("more_information", ())),
                     "acceptance": metrics.acceptance(o),
                     "cost_musd_per_task": 1e3 * float(o.cost_usd.mean()),
                     "n_give_up": int((o.action == "give_up").sum()),
                     "v1_same_mode_m": twin, "n_tasks_decision_differs_from_v1": differs})
    return rows


def _paired(o, ref, problems, ci: bool, tag: str | None = None) -> dict:
    """Gap (points) and saving (%) of `o` against `ref`, paired; with CIs when `ci`. Keys `gap`,
    `gap_lo`, ... or, with `tag`, `gap_vs_<tag>`, `gap_vs_<tag>_lo`, ..."""
    if ci:
        c = compare(o, ref, problems)
        out = {"gap": c["gap_points"][0], "gap_lo": c["gap_points"][1], "gap_hi": c["gap_points"][2],
               "saving": c["saving_pct"][0], "saving_lo": c["saving_pct"][1],
               "saving_hi": c["saving_pct"][2]}
    else:
        f = metrics.paired_frame(o, ref, ("x", "r"))
        one = np.ones(len(f))
        out = {"gap": stats.mean_diff("accepted_x", "accepted_r")(f, one),
               "saving": stats.saving_pct("cost_x", "cost_r")(f, one)}
    if tag is None:
        return out
    return {(k.replace("gap", f"gap_vs_{tag}", 1) if k.startswith("gap")
             else k.replace("saving", f"saving_vs_{tag}", 1)): v for k, v in out.items()}


def select(points: pd.DataFrame, A: float) -> tuple[pd.Series, bool]:
    """E4 (a): the cheapest point with acceptance >= A (ties: higher acceptance, then the name);
    else the highest-acceptance point (ties: cheaper, then the name), not matched."""
    c = points[points.acceptance >= A - TOL]
    if len(c):
        return c.sort_values(["cost_musd_per_task", "acceptance", "policy"],
                             ascending=[True, False, True]).iloc[0], True
    return points.sort_values(["acceptance", "cost_musd_per_task", "policy"],
                              ascending=[False, True, True]).iloc[0], False


def matched_rows(run: str, seed: int, prow: pd.DataFrame, outs: dict, problems, *, ci: bool,
                 comparators=COMPARATORS, subset: pd.Index | None = None, label: str = "") -> list:
    rows = []
    fams = [f for f in prow.family.unique() if f not in ("baseline", "reference")]
    for comp in comparators:
        ref = outs[comp] if subset is None else outs[comp].loc[subset]
        A = metrics.acceptance(ref)
        for fam in fams:
            pts = prow[prow.family == fam]
            if subset is not None:          # the family's points on the subset
                pts = pts.assign(acceptance=[metrics.acceptance(outs[p].loc[subset]) for p in pts.policy],
                                 cost_musd_per_task=[1e3 * float(outs[p].loc[subset].cost_usd.mean())
                                                     for p in pts.policy])
            pt, ok = select(pts, A)
            o = outs[pt.policy] if subset is None else outs[pt.policy].loc[subset]
            r = {"run": run, "seed": seed, "gate_seed": seed == stats.GATE_SEED, "subset": label or "all",
                 "family": fam, "comparator": comp, "comparator_acceptance": A,
                 "comparator_cost_musd_per_task": 1e3 * float(ref.cost_usd.mean()),
                 "matched": ok, "policy": pt.policy, "m": pt.m, "L": pt.L,
                 "acceptance": pt.acceptance, "cost_musd_per_task": pt.cost_musd_per_task,
                 "n_points": len(pts), "ci_conditional_on_selection": bool(ci)}
            r.update(_paired(o, ref, problems, ci))
            if (fam, comp) == C2:
                r["c2_saving_gt0_point"] = bool(ok and r["saving"] > 0)
                if ci:
                    r["c2_saving_ci_above0"] = bool(ok and r["saving_lo"] > 0)
            rows.append(r)
    return rows


def ladder_rows(seed: int, outs: dict, problems, ci: bool) -> list:
    """§13.2: v4 ladder at each L against perfect truncation and untruncated, same mode."""
    rows = []
    for mode, sfx in ((ESCALATE, ""), (ACCEPT, "_accept")):
        perf, untr = outs["ladder_perfect_truncation" + sfx], outs["ladder_untruncated" + sfx]
        cp, cu = float(perf.cost_usd.mean()), float(untr.cost_usd.mean())
        for L in LS:
            name = RouterV4(mode, max_loss=L, force_ladder=True).name
            o = outs[name]
            co = float(o.cost_usd.mean())
            r = {"seed": seed, "gate_seed": seed == stats.GATE_SEED, "policy": name, "mode": mode,
                 "L": L, "acceptance": metrics.acceptance(o), "cost_musd_per_task": 1e3 * co,
                 "n_give_up": int((o.action == "give_up").sum()),
                 "perfect_acceptance": metrics.acceptance(perf), "perfect_cost_musd_per_task": 1e3 * cp,
                 "perfect_n_give_up": int((perf.action == "give_up").sum()),
                 "untruncated_acceptance": metrics.acceptance(untr),
                 "untruncated_cost_musd_per_task": 1e3 * cu,
                 "share_of_perfect_saving": (cu - co) / (cu - cp) if cu != cp else None}
            for tag, ref in (("perfect", perf), ("untruncated", untr)):
                r.update(_paired(o, ref, problems, ci, tag))
            rows.append(r)
    return rows


def gate_metric_rows(run: str, outs: dict, pols, m, problems) -> list:
    floor = metrics.acceptance(outs["best_single"])
    refs = {tag: outs[tag] for tag in GATE_REFS}
    out = []
    for fam, par, p in pols:
        r = row(p.name, outs[p.name], refs, problems, floor, m)
        out.append({"run": run, "family": fam, "m": par["m"], "L": par["L"], **r, "floor": floor})
    return out


def acrouter_rows(seed: int, outs: dict, ac, cov, problems, ci: bool) -> list:
    rows = []
    for name, o in outs.items():
        x = o.loc[cov]
        r = {"seed": seed, "gate_seed": seed == stats.GATE_SEED, "subset": "acrouter_covered",
             "n_tasks": len(cov), "policy": name, "acceptance": metrics.acceptance(x),
             "cost_musd_per_task": 1e3 * float(x.cost_usd.mean()),
             "acrouter_acceptance": metrics.acceptance(ac),
             "acrouter_cost_musd_per_task": 1e3 * float(ac.cost_usd.mean())}
        r.update(_paired(x, ac, problems, ci, "acrouter"))
        rows.append(r)
    return rows


def shuffled(b, m, ctx) -> dict:
    folds = stats.dev_folds(m.tasks, stats.GATE_SEED)
    ok = success(m)
    rand_exp = 100 * float((ok.sum(axis=1) / m.available.sum(axis=1)).mean())
    accs = [metrics.acceptance(run_dev(b, m, ctx, folds, seed=stats.GATE_SEED, shuffle_seed=k))
            for k in range(N_SHUFFLES)]
    mean, lo, hi = shuffled_mean_interval(accs)
    return {"policy": b.name, "n_shuffles": N_SHUFFLES, "shuffled_mean": mean,
            "shuffled_mean_lo": lo, "shuffled_mean_hi": hi, "random_expected": rand_exp,
            "one_sided_check": "fail" if shuffled_check_fails(lo, rand_exp) else "pass"}


# ---------------------------------------------------------------------------------- the modes
def run_main(d, m, pols):
    problems = d["problems"]
    cov = covered(m.tasks)
    sub = m.subset(list(cov))
    points, matched, ladder, acr, acm = [], [], [], [], []
    gate = None
    for seed in stats.SEEDS:
        ci = seed == stats.GATE_SEED
        ctx = context(d, seed)
        outs = run_all(m, ctx, seed, pols)
        prow = pd.DataFrame(point_rows("main", seed, outs, pols))
        points.append(prow)
        matched += matched_rows("main", seed, prow, outs, problems, ci=ci)
        ladder += ladder_rows(seed, outs, problems, ci)
        rr = replay(ReleasedACRouter().fit(sub, ctx),
                    ReplayView.from_matrix(sub, d["content"].reindex(sub.tasks)), d["verifier"], seed=seed)
        ac = metrics.task_outcomes(rr, sub)
        acr += acrouter_rows(seed, outs, ac, cov, problems, ci)
        outs_ac = {**outs, "acrouter_released": ac}
        acm += matched_rows("main", seed, prow, outs_ac, problems, ci=ci,
                            comparators=("acrouter_released",), subset=cov, label="acrouter_covered")
        if ci:
            gate = gate_metric_rows("main", outs, pols, m, problems)
    ctx0 = context(d, stats.GATE_SEED)
    res = {"spec": "docs/research/S5_spec.md §7, §13.1-§13.3", "population": d["counts"][POP],
           "n_boot": N_BOOT, "seeds": list(stats.SEEDS), "gate_seed": stats.GATE_SEED,
           "margins": list(MS), "max_losses": list(LS), "comparators": list(COMPARATORS),
           "acrouter_covered": len(cov), "embedding": {"repo": embeddings.MINILM_REPO,
                                                       "revision": embeddings.MINILM_REVISION},
           "shuffled_v4_ladder": [shuffled(RouterV4(mode, force_ladder=True), m, ctx0)
                                  for mode in (ESCALATE, ACCEPT)]}
    return res, {"points": pd.concat(points), "matched": pd.DataFrame(matched + acm),
                 "ladder": pd.DataFrame(ladder), "acrouter": pd.DataFrame(acr),
                 "seed0": pd.DataFrame(gate)}


def run_lenient(d, m, pols):
    problems = d["problems"]
    s = stats.GATE_SEED
    outs = run_all(m, context(d, s), s, pols, lenient=True)
    prow = pd.DataFrame(point_rows("cruxeval_lenient", s, outs, pols))
    return {"points": prow,
            "matched": pd.DataFrame(matched_rows("cruxeval_lenient", s, prow, outs, problems, ci=True)),
            "ladder": pd.DataFrame(ladder_rows(s, outs, problems, True)),
            "seed0": pd.DataFrame(gate_metric_rows("cruxeval_lenient", outs, pols, m, problems))}


def _sweep(d, runs, problems):
    s = stats.GATE_SEED
    points, matched = [], []
    for run, mm, vf in runs:
        pols = all_policies(mm, success(mm))
        outs = run_all(mm, context(d, s, vf), s, pols, verifier_scale=vf)
        prow = pd.DataFrame(point_rows(run, s, outs, pols))
        points.append(prow)
        matched += matched_rows(run, s, prow, outs, problems, ci=False)
    return {"points": pd.concat(points), "matched": pd.DataFrame(matched)}


def run_price(d, m, _pols):
    runs = [(f"price_{mod}_x{f:g}", scaled_price(m, mod, f), 1.0)
            for mod in m.models for f in PRICE_FACTORS]
    return _sweep(d, runs, d["problems"])


def run_verifier(d, m, _pols):
    runs = [(f"verifier_x{f:g}", m, f) for f in VERIFIER_FACTORS]
    return _sweep(d, runs, d["problems"])


def price_ranges(points: pd.DataFrame, matched: pd.DataFrame) -> dict:
    """§13.3: the minimum and maximum of every reported number over the 16 price runs, per policy and
    per (family, comparator), from the per-run rows."""
    num = ["acceptance", "cost_musd_per_task", "n_give_up"]
    p = points.groupby("policy", sort=True)[num].agg(["min", "max"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p.insert(0, "n_runs", points.groupby("policy", sort=True).size())
    num = ["acceptance", "comparator_acceptance", "cost_musd_per_task", "gap", "saving"]
    g = matched.groupby(["family", "comparator"], sort=True)
    mm = g[num].agg(["min", "max"])
    mm.columns = [f"{a}_{b}" for a, b in mm.columns]
    mm.insert(0, "n_runs", g.size())
    mm.insert(1, "n_matched", g.matched.sum())
    mm.insert(2, "n_matched_saving_gt0", g.apply(lambda x: int((x.matched & (x.saving > 0)).sum())))
    return {"ranges_points": p.reset_index(), "ranges_matched": mm.reset_index()}


def run_ranges(_d, _m, _pols):
    return price_ranges(pd.read_csv(OUT / "s5_e2_price_points.csv"),
                        pd.read_csv(OUT / "s5_e2_price_matched.csv"))


MODES = {"main": run_main, "lenient": run_lenient, "price": run_price, "verifier": run_verifier,
         "ranges": run_ranges}


def main(mode: str) -> None:
    if mode == "ranges":                 # reads the committed price-sweep rows; no fit, no model files
        out = run_ranges(None, None, None)
        for k, df in out.items():
            df.round(10).to_csv(OUT / f"s5_e2_price_{k}.csv", index=False, lineterminator="\n")
        print(out["ranges_matched"].round(2).to_string(index=False))
        return
    embeddings.verify()
    d = inputs()
    m = d["mats"][POP]
    pols = all_policies(m, success(m))
    out = MODES[mode](d, m, pols)
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "main":
        res, out = out
        (OUT / "s5_e2_main.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    for k, df in out.items():
        df.round(10).to_csv(OUT / f"s5_e2_{mode}_{k}.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    mt = out["matched"]
    show = mt[mt.gate_seed] if "gate_seed" in mt else mt
    print(show[["run", "subset", "family", "comparator", "matched", "policy", "acceptance",
                "comparator_acceptance", "gap", "saving"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
