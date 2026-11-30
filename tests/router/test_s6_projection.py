"""S6 spec §5: the spend projection is arithmetic on measured Phase 5 token counts and is
byte-reproducible. No API call."""

from __future__ import annotations

import pytest

from router.experiments import s6_projection as P
from router.settings import REPO_ROOT


def test_worst_case_per_call():
    assert P.call_cost(341, 4096) == pytest.approx((341 * 5 + 4096 * 25) / 1e6)
    assert P.call_cost(341, 8192, batch=True) == pytest.approx(0.5 * (341 * 5 + 8192 * 25) / 1e6)
    assert P.max_calls(20.0, 341, 4096) == 192


def test_measured_rows_exclude_the_empty_response():
    d = P.measured()
    assert len(d) == 324 and (d.tokens_output > 0).all()


def test_stored_projection_rebuilds_byte_identically():
    d = P.measured()
    out = REPO_ROOT / "data" / "live" / "s6_spend_projection"
    assert P._csv(P.token_stats(d)) == (out / "token_stats.csv").read_bytes()
    assert P._csv(P.scenarios(d)) == (out / "scenarios.csv").read_bytes()


def test_pilot_reuse_counts():
    rows = {(r["runs_per_task_s7_2"], r["pilot_reused_in_s7_2"], r["batch"]): r
            for r in P.scenarios(P.measured())}
    assert rows[(2, True, False)]["total_calls"] == 130
    assert rows[(2, False, False)]["total_calls"] == 170
    assert rows[(2, True, True)]["worst_usd_max_tokens_8192"] <= 20.0
