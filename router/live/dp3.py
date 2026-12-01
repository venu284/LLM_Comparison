"""DP3 (CLAIMS §3, O14) on the S6 pilot, as ruled (S6 spec §7 (a) with (e) and (f); §10.7).

Input: one row per (model, task, run) with a boolean outcome column. Primary: all five pool models,
ground truth `hidden_pass`, oracle (f). Everything else is reported beside it and never changes the
verdict. Committed with tests on synthetic matrices before any pilot output is executed.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from router.settings import CI_LEVEL, DP3_GAP_SD_MULTIPLE, GATE_SEED, N_BOOT

STREAM = "s6_dp3_boot"


def matrix(df: pd.DataFrame, models: Sequence[str], col: str) -> tuple[np.ndarray, list[str], int]:
    """Y[m, t, r] (r = 0 for run 1, 1 for run 2) over complete cases: a task missing any cell of
    these models is dropped from every model. Returns (Y, tasks, n_dropped)."""
    d = df[df.model.isin(models)]
    all_tasks = sorted(d.task_id.unique())
    want = {(m, r) for m in models for r in (1, 2)}
    keep = [t for t in all_tasks
            if want <= set(zip(d[d.task_id == t].model, d[d.task_id == t].run))]
    Y = np.zeros((len(models), len(keep), 2), dtype=bool)
    idx = {(m, t, r): bool(v) for m, t, r, v in d[["model", "task_id", "run", col]].itertuples(index=False)}
    for i, m in enumerate(models):
        for j, t in enumerate(keep):
            for r in (1, 2):
                Y[i, j, r - 1] = idx[(m, t, r)]
    return Y, keep, len(all_tasks) - len(keep)


def best_single(Y: np.ndarray, order: Sequence[int], choose: int = 0) -> int:
    """Index of the highest acceptance on the choosing run; ties to the cheaper model (`order` is
    model indices cheapest first)."""
    acc = Y[:, :, choose].mean(axis=1)
    top = acc.max()
    return next(i for i in order if acc[i] == top)


def oracle(Y: np.ndarray, order: Sequence[int], b: int, mode: str, choose: int = 0) -> np.ndarray:
    """Per-task choice. (f) headroom: b where b passes on the choosing run, else the cheapest
    passer, else b. (a) cheap sufficiency: the cheapest passer, else b."""
    out = np.full(Y.shape[1], b, dtype=int)
    for t in range(Y.shape[1]):
        if mode == "f" and Y[b, t, choose]:
            continue
        passers = [i for i in order if Y[i, t, choose]]
        if passers:
            out[t] = passers[0]
    return out


def gap(Y: np.ndarray, order: Sequence[int], mode: str, choose: int = 0) -> dict:
    score = 1 - choose
    b = best_single(Y, order, choose)
    ch = oracle(Y, order, b, mode, choose)
    routed = Y[ch, np.arange(Y.shape[1]), score].mean()
    base = Y[b, :, score].mean()
    return {"b": b, "G": 100.0 * (routed - base), "routed_acc": 100.0 * routed,
            "b_acc": 100.0 * base, "choices": ch}


def run_sd(Y: np.ndarray) -> tuple[float, np.ndarray]:
    a = Y.mean(axis=1) * 100.0                       # [m, r]
    s = np.abs(a[:, 0] - a[:, 1]) / math.sqrt(2)
    return float(math.sqrt(np.mean(s ** 2))), s


def core(Y: np.ndarray, order: Sequence[int], mode: str = "f") -> dict:
    fwd = gap(Y, order, mode, choose=0)
    rev = gap(Y, order, mode, choose=1)
    sd, s_m = run_sd(Y)
    return {"G": fwd["G"], "G_reversed": rev["G"], "G_mean_both": (fwd["G"] + rev["G"]) / 2,
            "SD": sd, "s_m": s_m, "b": fwd["b"], "routed_acc": fwd["routed_acc"],
            "b_acc_run2": fwd["b_acc"], "choices": fwd["choices"],
            "acc": Y.mean(axis=1) * 100.0}


def bootstrap(Y: np.ndarray, order: Sequence[int], mode: str, n_boot: int = N_BOOT,
              seed: int = GATE_SEED, level: float = CI_LEVEL) -> dict:
    """95% cluster bootstrap over tasks; the whole computation re-run in each resample."""
    from router.sim import stats
    g = stats.rng(seed, STREAM, 0)
    T = Y.shape[1]
    Gs, SDs = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        ix = g.integers(0, T, size=T)
        c = core(Y[:, ix, :], order, mode)
        Gs[i], SDs[i] = c["G"], c["SD"]
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {"G_ci": [float(np.percentile(Gs, lo)), float(np.percentile(Gs, hi))],
            "SD_ci": [float(np.percentile(SDs, lo)), float(np.percentile(SDs, hi))],
            "n_boot": n_boot, "level": level, "stream": STREAM, "seed": seed}


def evaluate(df: pd.DataFrame, models: Sequence[str], price_order: Sequence[str],
             col: str = "hidden_pass", mode: str = "f", boot: bool = True,
             n_boot: int = N_BOOT) -> dict:
    """One DP3 evaluation. `price_order` lists model ids cheapest first."""
    models = list(models)
    Y, tasks, dropped = matrix(df, models, col)
    order = [models.index(m) for m in price_order if m in models]
    c = core(Y, order, mode)
    out = {"models": models, "ground_truth": col, "oracle": mode, "n_tasks": len(tasks),
           "n_tasks_dropped": dropped, "best_single": models[c["b"]],
           "acceptance_pct": {m: {"run1": round(float(c["acc"][i, 0]), 4),
                                  "run2": round(float(c["acc"][i, 1]), 4)}
                              for i, m in enumerate(models)},
           "s_m": {m: round(float(c["s_m"][i]), 4) for i, m in enumerate(models)},
           "G": round(c["G"], 4), "SD": round(c["SD"], 4),
           "threshold": round(DP3_GAP_SD_MULTIPLE * c["SD"], 4),
           "verdict": "yes" if c["G"] > DP3_GAP_SD_MULTIPLE * c["SD"] else "no",
           "sd_is_zero": c["SD"] == 0.0,
           "G_reversed": round(c["G_reversed"], 4), "G_mean_both": round(c["G_mean_both"], 4),
           "routed_acc_run2": round(c["routed_acc"], 4), "b_acc_run2": round(c["b_acc_run2"], 4),
           "oracle_choices": {t: models[k] for t, k in zip(tasks, c["choices"])},
           "sd_degrees_of_freedom": len(models)}
    if boot:
        bs = bootstrap(Y, order, mode, n_boot=n_boot)
        out.update({k: ([round(x, 4) for x in v] if isinstance(v, list) else v) for k, v in bs.items()})
    return out


def disagreement(df: pd.DataFrame, models: Sequence[str], col: str = "hidden_pass") -> dict:
    """P9: pilot tasks on which the models' run-1 outcomes are not all equal."""
    Y, tasks, _ = matrix(df, list(models), col)
    r1 = Y[:, :, 0]
    dis = [t for j, t in enumerate(tasks) if r1[:, j].any() and not r1[:, j].all()]
    return {"n_tasks": len(tasks), "n_disagree_run1": len(dis), "tasks": dis,
            "n_all_pass_run1": int(r1.all(axis=0).sum()), "n_all_fail_run1": int((~r1).all(axis=0).sum())}


def report(df: pd.DataFrame, all_models: Sequence[str], calibration: Sequence[str],
           price_order: Sequence[str], n_boot: int = N_BOOT) -> dict:
    """The primary verdict plus every report-only line (spec §10.7)."""
    primary = evaluate(df, all_models, price_order, "hidden_pass", "f", n_boot=n_boot)
    n = primary["n_tasks"]
    return {
        "label": f"DP3 (S6 pilot): {primary['verdict']} — {n} tasks, 2 runs, "
                 f"{len(all_models)} models; pilot scale",
        "primary": primary,
        "report_only": {
            "oracle_a_cheap_sufficiency": evaluate(df, all_models, price_order, "hidden_pass", "a",
                                                   n_boot=n_boot),
            "calibration_models_only": evaluate(df, calibration, price_order, "hidden_pass", "f",
                                                n_boot=n_boot),
            "p9_full_suite_ground_truth": evaluate(df, all_models, price_order, "full_pass", "f",
                                                   n_boot=n_boot),
            "p9_run1_disagreement": disagreement(df, all_models, "hidden_pass"),
        },
    }
