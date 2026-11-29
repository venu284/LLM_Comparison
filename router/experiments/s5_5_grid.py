"""S5.5 I1: the extended margin grid and K4 (b) re-applied on it (docs/research/S5_5_spec.md §2.1, §9.1).

Development figures on the headline development split (195 tasks, `s4_v1.inputs()`), seeds 0-4,
`stats.dev_folds`; seed 0 is the gate seed. All eight models known.

Policies (each a logged version):
- v1 and v1 accept over `MS_EXT` = {0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30};
- v4 and v4 accept: the m trace over `MS_EXT` at L = 2.0 and the L trace {0.5, 1, 2, 4} at m = 0.02;
- E2's comparators (`s5_e2.COMPARATORS`).

Outputs:
- `points`: per (seed, policy) acceptance, cost, give-ups and the tasks decided differently from v1
  in the same mode and at the same m;
- `matched`: E4 (a)'s matching (`s5_e2.select`) of every family against every comparator; paired
  CIs on the gate seed, conditional on the selected point;
- `k4`: K4 (b) per seed: v4's and v1's matched savings against `fixed_cascade_escalate`, and
  whether v4's is strictly above v1's (tolerance 1e-9). The gate seed decides.

Run from the repo root:  pipeline/venv/bin/python -m router.experiments.s5_5_grid
Writes router/experiments/out/s5_5_grid_{points,matched,k4}.csv.
"""

from __future__ import annotations

import pandas as pd

from router.baselines import embeddings
from router.baselines.common import ACCEPT, ESCALATE, success
from router.baselines.run import default_baselines
from router.core.policy import DEFAULT_MARGIN, RouterV1
from router.core.rescue import MAX_LOSS
from router.core.v4 import RouterV4
from router.experiments import s5_e2 as E2
from router.experiments.s4_v1 import inputs
from router.settings import REPO_ROOT
from router.sim import stats

OUT = REPO_ROOT / "router" / "experiments" / "out"
POP = "headline"
MS_EXT = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
K4_COMPARATOR = "fixed_cascade_escalate"
TOL = 1e-9


def traced() -> list[tuple[str, dict, object]]:
    out = []
    for mode, fam in ((ESCALATE, "v1"), (ACCEPT, "v1_accept")):
        out += [(fam, {"m": m, "L": None}, RouterV1(mode=mode, margin=m)) for m in MS_EXT]
    pts = sorted({(m, MAX_LOSS) for m in MS_EXT} | {(DEFAULT_MARGIN, L) for L in E2.LS})
    for mode, fam in ((ESCALATE, "v4"), (ACCEPT, "v4_accept")):
        out += [(fam, {"m": m, "L": L}, RouterV4(mode, margin=m, max_loss=L)) for m, L in pts]
    return out


def policies(m) -> list[tuple[str, dict, object]]:
    base = [("baseline", {"m": None, "L": None}, b) for b in default_baselines(m.models)
            if b.name in E2.COMPARATORS]
    out = traced() + base
    names = [p.name for _, _, p in out]
    assert len(names) == len(set(names)), "policy names collide"
    assert {p.name for _, _, p in base} == set(E2.COMPARATORS)
    return out


def k4_rows(matched: pd.DataFrame) -> list[dict]:
    rows = []
    mt = matched[(matched.comparator == K4_COMPARATOR) & (matched.subset == "all")]
    for seed, g in mt.groupby("seed", sort=True):
        for v4, v1 in (("v4", "v1"), ("v4_accept", "v1_accept")):
            a = g[g.family == v4].iloc[0]
            b = g[g.family == v1].iloc[0]
            rows.append({"seed": seed, "gate_seed": seed == stats.GATE_SEED, "family": v4,
                         "v1_family": v1, "comparator": K4_COMPARATOR,
                         "v4_matched": bool(a.matched), "v4_policy": a.policy, "v4_gap": a.gap,
                         "v4_saving": a.saving, "v4_saving_lo": a.get("saving_lo"),
                         "v4_saving_hi": a.get("saving_hi"),
                         "v1_matched": bool(b.matched), "v1_policy": b.policy, "v1_gap": b.gap,
                         "v1_saving": b.saving,
                         "v4_saving_strictly_above_v1": bool(a.matched and b.matched
                                                             and a.saving > b.saving + TOL),
                         "plan_text_saving_gt0": bool(a.matched and a.saving > 0)})
    return rows


def run():
    embeddings.verify()
    d = inputs()
    m = d["mats"][POP]
    pols = policies(m)
    problems = d["problems"]
    points, matched = [], []
    for seed in stats.SEEDS:
        ci = seed == stats.GATE_SEED
        outs = E2.run_all(m, E2.context(d, seed), seed, pols)
        prow = pd.DataFrame(E2.point_rows("main", seed, outs, pols))
        points.append(prow)
        matched += E2.matched_rows("main", seed, prow, outs, problems, ci=ci)
    points = pd.concat(points)
    matched = pd.DataFrame(matched)
    return {"points": points, "matched": matched, "k4": pd.DataFrame(k4_rows(matched))}


def main() -> None:
    out = run()
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        df.round(10).to_csv(OUT / f"s5_5_grid_{k}.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(out["k4"].round(3).to_string(index=False))
    p = out["points"]
    g = p[p.gate_seed & p.family.isin(["v1", "v1_accept", "v4", "v4_accept"])]
    print(g[["policy", "acceptance", "cost_musd_per_task", "n_give_up",
             "n_tasks_decision_differs_from_v1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
