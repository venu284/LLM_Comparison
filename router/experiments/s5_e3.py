"""S5 checkpoint 3: E3 (S5.4), simulated verifier noise (docs/research/S5_spec.md §8, §13.4; ruling E5
(a)). A sensitivity analysis only (S0.11, R1).

Headline development split (195 tasks, `s4_v1.inputs()`), seeds 0-4, `stats.dev_folds`, gate seed 0.
Per seed, every simulated verifier is a `NoiseVerifier` over the population's 195 x 8 cells (the S0.1
truth under the main rule), drawn from stream `s5_e3_noise` (id 35): one uniform per cell shared by
every noise type and epsilon (common random numbers). Routers and baselines are fitted and scored
with it (the training verdicts are simulated too); acceptance is scored by the S0.1 truth.

Noise types: `uniform` (false pass = false reject = eps), `one_sided` (false pass = eps),
`false_reject_only` (false reject = eps), `difficulty` (both rates eps_q = min(1, 2 eps rho_q), rho_q
the task's average rank by the eight models' mean failure rate, ascending, over n). eps in
{0, 0.1, 0.2, 0.3}; eps = 0 runs once per mask (type `none`). Masks: `real_mask` (main, E5 (a)):
every cell whose real-verifier state is not SIGNAL gives UNKNOWN and charges no run; `no_mask`
(variant (b)): every cell gives a simulated verdict.

Policies: router v1 and v4 in both modes at the default point, Rule A escalated with predicted cells
(C2's bar), both fixed cascades, the best single model. Per (mask, type, eps, seed, policy):
acceptance, cost, give-ups, the realised false-pass and false-reject rates over the cells the
verifier judges, and paired gap and saving against the same policy under the real verifier and
against Rule A escalated under the same noise (CIs on the gate seed, 1,000 resamples).

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_e3 {real_mask|no_mask}
Writes router/experiments/out/s5_e3_<mask>.csv (and, with real_mask, s5_e3_real_verifier.csv).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from router.baselines.cascade import FixedCascade
from router.baselines.common import ACCEPT, ESCALATE, Context, success
from router.baselines.lookup import CellRule
from router.baselines.run import run_dev
from router.baselines.static import BestSingle
from router.core.policy import RouterV1
from router.core.v4 import RouterV4
from router.experiments.s2_baselines import compare
from router.experiments.s4_v1 import inputs
from router.settings import REPO_ROOT
from router.sim import metrics, stats
from router.sim.verifier import PASS, SIGNAL, UNKNOWN, NoiseVerifier

OUT = REPO_ROOT / "router" / "experiments" / "out"
POP = "headline"
STREAM = "s5_e3_noise"
EPS = (0.1, 0.2, 0.3)
TYPES = ("uniform", "one_sided", "false_reject_only", "difficulty")
BAR = "ruleA_escalate_pred"


def policies():
    return [RouterV1(), RouterV1(mode=ACCEPT), RouterV4(ESCALATE), RouterV4(ACCEPT),
            CellRule("A", ESCALATE, "pred"), FixedCascade(ACCEPT), FixedCascade(ESCALATE), BestSingle()]


def rho(truth: pd.DataFrame) -> pd.Series:
    """The task's average rank by the eight models' mean failure rate, ascending, over n (§13.4)."""
    fail = 1.0 - truth.astype(float).mean(axis=1)
    return fail.rank(method="average") / len(fail)


def rates(kind: str, eps: float, r: pd.Series):
    if kind == "none":
        return 0.0, 0.0
    if kind == "uniform":
        return eps, eps
    if kind == "one_sided":
        return eps, 0.0
    if kind == "false_reject_only":
        return 0.0, eps
    if kind == "difficulty":
        q = (2.0 * eps * r).clip(upper=1.0)
        return q, q
    raise ValueError(kind)


def configs():
    yield "none", 0.0
    for kind in TYPES:
        for eps in EPS:
            yield kind, eps


def real_no_signal(m, verifier) -> pd.DataFrame:
    return pd.DataFrame({x: [verifier.check(t, x).state != SIGNAL for t in m.tasks] for x in m.models},
                        index=m.tasks)


def realised(nv, truth, judged) -> dict:
    """False-pass and false-reject rates over the cells the verifier judges."""
    tp = {"fp": 0, "n_fail": 0, "fr": 0, "n_ok": 0}
    for t in truth.index:
        for x in truth.columns:
            if not judged.at[t, x]:
                continue
            v = nv.check(t, x).verdict
            assert v != UNKNOWN
            if truth.at[t, x]:
                tp["n_ok"] += 1
                tp["fr"] += v != PASS
            else:
                tp["n_fail"] += 1
                tp["fp"] += v == PASS
    return {"realised_false_pass": tp["fp"] / tp["n_fail"] if tp["n_fail"] else None,
            "realised_false_reject": tp["fr"] / tp["n_ok"] if tp["n_ok"] else None,
            "n_judged_true_failures": tp["n_fail"], "n_judged_true_successes": tp["n_ok"]}


def _paired(o, ref, problems, ci: bool, tag: str) -> dict:
    if ci:
        c = compare(o, ref, problems)
        g, s = c["gap_points"], c["saving_pct"]
        return {f"gap_vs_{tag}": g[0], f"gap_vs_{tag}_lo": g[1], f"gap_vs_{tag}_hi": g[2],
                f"saving_vs_{tag}": s[0], f"saving_vs_{tag}_lo": s[1], f"saving_vs_{tag}_hi": s[2]}
    f = metrics.paired_frame(o, ref, ("x", "r"))
    one = np.ones(len(f))
    return {f"gap_vs_{tag}": stats.mean_diff("accepted_x", "accepted_r")(f, one),
            f"saving_vs_{tag}": stats.saving_pct("cost_x", "cost_r")(f, one)}


def run(mask: str):
    d = inputs()
    m = d["mats"][POP]
    problems = d["problems"]
    truth = success(m)
    r = rho(truth)
    no_signal = real_no_signal(m, d["verifier"]) if mask == "real_mask" else None
    judged = (~no_signal) if no_signal is not None else pd.DataFrame(True, index=m.tasks, columns=m.models)
    rows, real_rows = [], []
    for seed in stats.SEEDS:
        ci = seed == stats.GATE_SEED
        folds = stats.dev_folds(m.tasks, seed)
        rctx = Context(d["verifier"], content=d["content"], problem_of=problems, seed=seed)
        real = {p.name: run_dev(p, m, rctx, folds, seed=seed) for p in policies()}
        for name, o in real.items():
            real_rows.append({"seed": seed, "gate_seed": ci, "policy": name,
                              "acceptance": metrics.acceptance(o),
                              "cost_musd_per_task": 1e3 * float(o.cost_usd.mean()),
                              "n_give_up": int((o.action == "give_up").sum())})
        for kind, eps in configs():
            fp, fr = rates(kind, eps, r)
            nv = NoiseVerifier(truth, false_pass=fp, false_reject=fr, seed=seed, no_signal=no_signal,
                               stream=STREAM)
            ctx = Context(nv, content=d["content"], problem_of=problems, seed=seed)
            outs = {p.name: run_dev(p, m, ctx, folds, seed=seed) for p in policies()}
            base = {"mask": mask, "type": kind, "eps": eps, "seed": seed, "gate_seed": ci,
                    "eps_mean_false_pass": float(np.mean(fp)), "eps_mean_false_reject": float(np.mean(fr)),
                    **realised(nv, truth, judged)}
            for name, o in outs.items():
                row = {**base, "policy": name, "acceptance": metrics.acceptance(o),
                       "cost_musd_per_task": 1e3 * float(o.cost_usd.mean()),
                       "n_give_up": int((o.action == "give_up").sum()),
                       "real_acceptance": metrics.acceptance(real[name]),
                       "real_cost_musd_per_task": 1e3 * float(real[name].cost_usd.mean())}
                row.update(_paired(o, real[name], problems, ci, "real"))
                if name != BAR:
                    row.update(_paired(o, outs[BAR], problems, ci, "bar"))
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(real_rows)


if __name__ == "__main__":
    mask = sys.argv[1] if len(sys.argv) > 1 else "real_mask"
    if mask not in ("real_mask", "no_mask"):
        raise SystemExit(f"unknown mask {mask}")
    rows, real = run(mask)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.round(10).to_csv(OUT / f"s5_e3_{mask}.csv", index=False, lineterminator="\n")
    if mask == "real_mask":
        real.round(10).to_csv(OUT / "s5_e3_real_verifier.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    g = rows[rows.gate_seed]
    print(g[["type", "eps", "policy", "acceptance", "cost_musd_per_task", "gap_vs_real", "saving_vs_real",
             "realised_false_pass", "realised_false_reject"]].round(3).to_string(index=False))
