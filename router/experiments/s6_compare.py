"""S6.6 comparison of the Phase 5 re-run with the frozen Phase 5 snapshot (S6 spec §2.5).

Reads `data/phase5_results.csv` (read-only) and the two re-run collections; writes
`data/live/s6_rerun_compare/`:
- `rows.csv`: one row per Phase 5 run: the frozen pass and test count next to each variant's;
- `rq1.csv`: the Phase 6 RQ1 test (model x outcome chi-squared, `build_stats_report`) under the
  three zero-test treatments, on the frozen data and on each variant's outcomes.

Deterministic: no timestamps or durations (those stay in the collection logs).
"""

from __future__ import annotations

import csv
import math
import tempfile
from pathlib import Path

import pandas as pd

from router.settings import PHASE5_CSV, REPO_ROOT

LIVE_DIR = REPO_ROOT / "data" / "live"
OUT = LIVE_DIR / "s6_rerun_compare"
VARIANTS = ("s6_rerun_p5extract", "s6_rerun_fixed")
KEY = ["task_id", "model_name", "run_number"]
TREATMENTS = ("keep", "drop_all", "drop_artifactual")


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1"])


def load_variant(name: str) -> pd.DataFrame:
    f = pd.read_csv(LIVE_DIR / name / "outputs.csv")
    for c in ("full_pass", "extraction_success", "executed", "think_stripped"):
        f[c] = _bool(f[c])
    return f


def _change(p5: bool, now: bool) -> str:
    return {(True, True): "same_pass", (False, False): "same_fail",
            (False, True): "fail_to_pass", (True, False): "pass_to_fail"}[(p5, now)]


def rows_table(p5: pd.DataFrame, variants: dict) -> pd.DataFrame:
    t = p5[KEY + ["pass_fail", "tests_total", "extraction_success"]].rename(
        columns={"pass_fail": "p5_pass", "tests_total": "p5_tests_total",
                 "extraction_success": "p5_extraction_success"})
    for name, v in variants.items():
        short = name.replace("s6_rerun_", "")
        v = v[KEY + ["full_pass", "tests_collected", "tests_expected", "failure_mode", "runner_error",
                     "extraction_method", "think_stripped"]].rename(
            columns={c: f"{short}_{c}" for c in ["full_pass", "tests_collected", "tests_expected",
                                                 "failure_mode", "runner_error", "extraction_method",
                                                 "think_stripped"]})
        t = t.merge(v, on=KEY, how="left", validate="one_to_one")
        t[f"{short}_change"] = [_change(bool(a), bool(b)) for a, b in zip(t["p5_pass"], t[f"{short}_full_pass"])]
    return t.sort_values(KEY).reset_index(drop=True)


def _rq1(csv_path: Path) -> list[dict]:
    from analysis.data import load_experiment_data
    from analysis.stats import build_stats_report

    import dataclasses

    from analysis import failure_taxonomy as ft

    out = []
    for tr in TREATMENTS + ("drop_artifactual_except_defective_task",):
        if tr == "drop_artifactual_except_defective_task":
            # `drop_artifactual` without the `defective_task` label: API-013 and CSS-012 stay in,
            # since the reference solutions pass in the sandbox (S6 spec §2.5). Other artifactual
            # labels (truncated output, extraction failure) are still dropped.
            k = load_experiment_data(csv_path=csv_path, prefer_database=False, zero_test_treatment="keep")
            drop = k.runs["failure_mode_derived"].isin(ft.ARTIFACTUAL_LABELS - {ft.DEFECTIVE_TASK})
            d = dataclasses.replace(k, runs=k.runs[~drop].reset_index(drop=True),
                                    excluded_zero_tests=True, treatment=tr, dropped_rows=int(drop.sum()))
        else:
            d = load_experiment_data(csv_path=csv_path, prefer_database=False, zero_test_treatment=tr)
        c = build_stats_report(d).overall_chi2
        out.append({"treatment": tr, "n": c.n, "dropped": int(d.dropped_rows),
                    "chi2": c.chi2, "dof": c.dof, "p_value": c.p_value, "cramers_v": c.cramers_v,
                    "test_used": c.test_used})
    return out


def phase5_shaped(p5: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    """The frozen CSV's columns with pass, test count and extraction taken from the re-run."""
    f = p5.drop(columns=["pass_fail", "tests_total", "extraction_success", "tests_passed"]).merge(
        v[KEY + ["full_pass", "tests_collected", "n_passed", "extraction_success"]], on=KEY,
        how="left", validate="one_to_one")
    return f.rename(columns={"full_pass": "pass_fail", "tests_collected": "tests_total",
                             "n_passed": "tests_passed"})[p5.columns]


def _fmt(x):
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.6g}"
    return x


def main() -> None:
    p5 = pd.read_csv(PHASE5_CSV)
    p5["pass_fail"] = _bool(p5["pass_fail"])
    p5["extraction_success"] = _bool(p5["extraction_success"])
    variants = {n: load_variant(n) for n in VARIANTS}
    OUT.mkdir(parents=True, exist_ok=True)
    rows_table(p5, variants).to_csv(OUT / "rows.csv", index=False, lineterminator="\n")

    rq1 = [dict(source="phase5_frozen", **r) for r in _rq1(PHASE5_CSV)]
    with tempfile.TemporaryDirectory() as d:
        for name, v in variants.items():
            path = Path(d) / f"{name}.csv"
            phase5_shaped(p5, v).to_csv(path, index=False)
            rq1 += [dict(source=name, **r) for r in _rq1(path)]
    with open(OUT / "rq1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rq1[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: _fmt(v) for k, v in r.items()} for r in rq1)
    print((OUT / "rq1.csv").read_text())


if __name__ == "__main__":
    main()
