"""S6.3 split manifest (docs/research/S6_spec.md §3)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from router.live import testsplit
from router.settings import REPO_ROOT
from router.sim import stats

MANIFEST = REPO_ROOT / "data" / "live" / "test_split.json"
REFERENCE_TESTS = REPO_ROOT / "data" / "live" / "s6_reference" / "tests.csv"


def _ids(n, task="T-001"):
    return [f"{task}::t{i:02d}" for i in range(n)]


def test_stream_is_registered_in_the_s6_range():
    assert stats.STREAM_IDS["s6_test_split"] == 50
    assert all(50 <= i <= 59 for name, i in stats.STREAM_IDS.items() if name.startswith("s6_"))


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
def test_hidden_first_disjoint_cover_and_nested(n):
    t = testsplit.split_task("T-001", 3, _ids(n))
    assert len(t["hidden"]) == -(-n // 2)
    assert not set(t["hidden"]) & set(t["visible_order"])
    assert sorted(t["hidden"] + t["visible_order"]) == t["test_ids"]
    sets = [set(testsplit.visible_set(t, k)) for k in t["achievable_k"]]
    assert all(a <= b for a, b in zip(sets, sets[1:]))
    assert t["achievable_f"] == [round(k / n, 6) for k in range(n - len(t["hidden"]) + 1)]


def test_nominal_levels_never_exceed_the_nominal_fraction():
    for n in range(4, 14):
        t = testsplit.split_task("T-001", 0, _ids(n))
        for f, k in t["k_at_nominal_f"].items():
            assert k / n <= float(f) + 1e-12
            assert k == len(t["visible_order"]) or (k + 1) / n > float(f)


def test_draw_depends_on_seed_and_task_index_not_on_input_order():
    ids = _ids(10)
    a = testsplit.split_task("T-001", 2, ids)
    assert a == testsplit.split_task("T-001", 2, ids[::-1])
    assert a != testsplit.split_task("T-001", 5, ids)
    assert a != testsplit.split_task("T-001", 2, ids, seed=1)


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError):
        testsplit.split_task("T-001", 0, ["a", "a", "b", "c", "d"])


def test_grade_split():
    t = testsplit.split_task("T-001", 0, _ids(6))
    states = {i: "passed" for i in t["test_ids"]}
    assert testsplit.grade_split(t, states, 2) == {"hidden_pass": True, "visible_pass": True, "full_pass": True}
    states[t["hidden"][0]] = "skipped"
    g = testsplit.grade_split(t, states, 2)
    assert g["hidden_pass"] is False and g["visible_pass"] is True and g["full_pass"] is False
    assert testsplit.grade_split(t, states, 0)["visible_pass"] is None


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built yet")
def test_committed_manifest_rebuilds_byte_for_byte_from_the_reference_ids():
    raw = testsplit.dumps(testsplit.build_from_reference(REFERENCE_TESTS))
    assert raw == MANIFEST.read_bytes()
    m = testsplit.load(MANIFEST)
    assert len(m["tasks"]) == 65 and m["seed"] == 0 and m["stream"] == {"name": "s6_test_split", "id": 50}
    spec = (REPO_ROOT / "docs" / "research" / "S6_spec.md").read_text()
    assert hashlib.sha256(raw).hexdigest() in spec
