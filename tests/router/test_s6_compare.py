"""S6.6 comparison (docs/research/S6_spec.md §2.5): rebuilt from the committed collections."""

from __future__ import annotations

import pandas as pd
import pytest

from router.experiments import s6_compare as C
from router.settings import PHASE5_CSV

HAVE = all((C.LIVE_DIR / v / "outputs.csv").exists() for v in C.VARIANTS) and (C.OUT / "rows.csv").exists()


def test_change_classes():
    assert C._change(True, True) == "same_pass" and C._change(False, True) == "fail_to_pass"
    assert C._change(True, False) == "pass_to_fail" and C._change(False, False) == "same_fail"


@pytest.mark.skipif(not HAVE, reason="re-run collections not present")
def test_rows_table_rebuilds_byte_for_byte_and_covers_all_325(tmp_path):
    p5 = pd.read_csv(PHASE5_CSV)
    p5["pass_fail"] = C._bool(p5["pass_fail"])
    p5["extraction_success"] = C._bool(p5["extraction_success"])
    t = C.rows_table(p5, {n: C.load_variant(n) for n in C.VARIANTS})
    out = tmp_path / "rows.csv"
    t.to_csv(out, index=False, lineterminator="\n")
    assert out.read_bytes() == (C.OUT / "rows.csv").read_bytes()
    assert len(t) == 325


@pytest.mark.skipif(not HAVE, reason="re-run collections not present")
def test_phase5_shaped_keeps_the_frozen_columns_and_row_count():
    p5 = pd.read_csv(PHASE5_CSV)
    f = C.phase5_shaped(p5, C.load_variant("s6_rerun_fixed"))
    assert list(f.columns) == list(p5.columns) and len(f) == len(p5)
