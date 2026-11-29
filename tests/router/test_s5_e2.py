"""E2 helpers (docs/research/S5_spec.md §13.2, §13.3) on toy data: the matching rule, the policy list
and the ladder references."""

import pandas as pd
import pytest

from router.baselines.common import ACCEPT, ESCALATE, success
from router.baselines.run import run_dev
from router.core.v4 import RouterV4
from router.experiments import s5_e2 as E
from router.sim import metrics

from tests.router.test_core_v2 import toy_setup


def _pts(rows):
    return pd.DataFrame(rows, columns=["policy", "acceptance", "cost_musd_per_task", "m", "L"])


def test_select_cheapest_reaching_A_with_ties():
    p = _pts([("a", 80.0, 5.0, 0, None), ("b", 82.0, 3.0, 0, None), ("c", 85.0, 3.0, 0, None),
              ("d", 79.0, 1.0, 0, None)])
    pt, ok = E.select(p, 80.0)
    assert ok and pt.policy == "c"                       # cost tie 3.0: the higher acceptance
    pt, ok = E.select(p, 80.0 + 5e-10)                   # inside the tolerance, a still reaches A
    assert ok and pt.policy == "c"
    pt, ok = E.select(p, 90.0)
    assert not ok and pt.policy == "c"                   # not matched: the highest acceptance
    p2 = _pts([("z", 80.0, 3.0, 0, None), ("y", 80.0, 3.0, 0, None)])
    assert E.select(p2, 70.0)[0].policy == "y"           # full tie: the name


def test_policy_list_traces_and_names():
    m, ctx, folds = toy_setup()
    pols = E.all_policies(m, success(m))
    fam = pd.Series([f for f, _, _ in pols]).value_counts()
    assert fam["v1"] == fam["v1_accept"] == 5
    assert fam["v4"] == fam["v4_accept"] == 8             # two 1-D traces through (0.02, 2.0)
    assert fam["v4_ladder"] == fam["v4_ladder_accept"] == 4 and fam["reference"] == 4
    names = {p.name for _, _, p in pols}
    assert {"router_v1", "router_v4", "router_v4_m0.1", "router_v4_L0.5", "router_v4_ladder",
            "ladder_perfect_truncation_accept", "ruleA_escalate_pred", "knn"} <= names


@pytest.mark.parametrize("mode", [ESCALATE, ACCEPT])
def test_perfect_truncation_keeps_the_untruncated_acceptance_at_no_more_cost(mode):
    """Giving up only where no later rung succeeds loses no accepted task: same acceptance as the
    untruncated ladder, per task, and no task costs more."""
    m, ctx, folds = toy_setup()
    truth = success(m)
    perf = run_dev(E.LadderReference(mode, "perfect_truncation", truth), m, ctx, folds, seed=0)
    untr = run_dev(E.LadderReference(mode, "untruncated", truth), m, ctx, folds, seed=0)
    assert (perf.accepted == untr.accepted).all()
    assert (perf.cost_usd <= untr.cost_usd + 1e-15).all()
    assert int((untr.action == "give_up").sum()) == 0
    assert int((perf.action == "give_up").sum()) > 0      # the toy has unsolvable ladders
    lad = run_dev(RouterV4(mode, force_ladder=True), m, ctx, folds, seed=0)
    assert metrics.acceptance(lad) <= metrics.acceptance(untr) + 1e-9


def test_paired_tag_names_follow_the_repo_convention():
    m, ctx, folds = toy_setup()
    o = run_dev(RouterV4(), m, ctx, folds, seed=0)
    r = run_dev(RouterV4(force_ladder=True), m, ctx, folds, seed=0)
    problems = pd.Series(m.tasks, index=m.tasks)
    a = E._paired(o, r, problems, False, "x")
    assert set(a) == {"gap_vs_x", "saving_vs_x"}
    b = E._paired(o, r, problems, False)
    assert a["gap_vs_x"] == b["gap"] and a["saving_vs_x"] == b["saving"]
