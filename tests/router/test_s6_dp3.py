"""DP3 computation (S6 spec §7, §10.7) on hand-computed synthetic matrices. Committed before any
pilot output is executed."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from router.live import dp3 as D
from router.sim import stats

ORDER = ["A", "B", "C"]          # cheapest first


def frame(cells: dict, col="hidden_pass") -> pd.DataFrame:
    """cells: model -> list of (run1, run2) per task t1.."""
    rows = []
    for m, pairs in cells.items():
        for j, (y1, y2) in enumerate(pairs):
            rows += [{"model": m, "task_id": f"t{j + 1}", "run": 1, col: bool(y1), "full_pass": bool(y1)},
                     {"model": m, "task_id": f"t{j + 1}", "run": 2, col: bool(y2), "full_pass": bool(y2)}]
    return pd.DataFrame(rows)


EX1 = {"A": [(1, 1), (0, 0), (1, 0), (0, 0)],
       "B": [(1, 1), (1, 1), (0, 0), (0, 1)],
       "C": [(1, 1), (1, 1), (1, 1), (0, 0)]}
EX2 = {"A": [(1, 1), (0, 0), (1, 1), (0, 0)],
       "B": [(1, 1), (1, 1), (0, 0), (1, 1)],
       "C": [(1, 1), (1, 1), (1, 1), (0, 0)]}


def test_stream_52_registered():
    assert stats.STREAM_IDS["s6_dp3_boot"] == 52


def test_example_1_headroom_and_cheap_sufficiency_differ():
    f = D.evaluate(frame(EX1), ORDER, ORDER, mode="f", boot=False)
    a = D.evaluate(frame(EX1), ORDER, ORDER, mode="a", boot=False)
    assert f["best_single"] == "C"
    assert f["G"] == 0.0                                   # C kept everywhere
    assert a["G"] == -25.0                                 # A, B, A, C on run 2: 50 vs 75
    sd = math.sqrt((2 * (25 / math.sqrt(2)) ** 2) / 3)
    assert f["SD"] == pytest.approx(round(sd, 4))
    assert f["verdict"] == "no" and f["threshold"] == pytest.approx(round(2 * sd, 4))


def test_example_2_tie_goes_to_cheaper_and_sd_zero():
    r = D.evaluate(frame(EX2), ORDER, ORDER, mode="f", boot=False)
    assert r["best_single"] == "B"                         # B and C tie at 75 on run 1
    assert r["oracle_choices"] == {"t1": "B", "t2": "B", "t3": "A", "t4": "B"}
    assert r["G"] == 25.0 and r["SD"] == 0.0 and r["sd_is_zero"]
    assert r["verdict"] == "yes"
    assert r["G_reversed"] == 25.0 and r["G_mean_both"] == 25.0


def test_equal_models_give_no():
    same = {m: [(1, 1), (0, 0)] for m in ORDER}
    r = D.evaluate(frame(same), ORDER, ORDER, boot=False)
    assert r["G"] == 0.0 and r["SD"] == 0.0 and r["verdict"] == "no"


def test_price_order_not_list_order_decides_ties():
    r = D.evaluate(frame(EX2), ["C", "B", "A"], ORDER, boot=False)
    assert r["best_single"] == "B"


def test_complete_cases_drop_a_task_with_a_missing_cell():
    df = frame(EX2)
    df = df[~((df.model == "C") & (df.task_id == "t4") & (df.run == 2))]
    r = D.evaluate(df, ORDER, ORDER, boot=False)
    assert r["n_tasks"] == 3 and r["n_tasks_dropped"] == 1


def test_bootstrap_is_reproducible_and_brackets_the_point():
    rng = np.random.default_rng(7)
    rows = [{"model": m, "task_id": f"t{t}", "run": r, "hidden_pass": bool(rng.random() < p),
             "full_pass": False}
            for m, p in zip(ORDER, (0.3, 0.5, 0.7)) for t in range(20) for r in (1, 2)]
    df = pd.DataFrame(rows)
    a = D.evaluate(df, ORDER, ORDER, n_boot=200)
    b = D.evaluate(df, ORDER, ORDER, n_boot=200)
    assert a == b and a["stream"] == "s6_dp3_boot" and a["n_boot"] == 200
    assert a["G_ci"][0] <= a["G_ci"][1] and a["SD_ci"][0] <= a["SD_ci"][1]


def test_disagreement_and_report_lines():
    d = D.disagreement(frame(EX1), ORDER)
    assert d == {"n_tasks": 4, "n_disagree_run1": 2, "tasks": ["t2", "t3"],
                 "n_all_pass_run1": 1, "n_all_fail_run1": 1}
    rep = D.report(frame(EX2), ORDER, ["A", "C"], ORDER, n_boot=50)
    assert rep["label"].startswith("DP3 (S6 pilot): yes — 4 tasks, 2 runs, 3 models")
    ro = rep["report_only"]
    assert set(ro) == {"oracle_a_cheap_sufficiency", "calibration_models_only",
                       "p9_full_suite_ground_truth", "p9_run1_disagreement"}
    assert ro["calibration_models_only"]["models"] == ["A", "C"]
    assert ro["p9_full_suite_ground_truth"]["ground_truth"] == "full_pass"
