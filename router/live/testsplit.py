"""S6.3 hidden/visible test split (docs/research/S6_spec.md §3).

Per task: sort the test ids, draw one permutation with `stats.rng(GATE_SEED, "s6_test_split",
task_index)` (task_index = position in the sorted list of task ids), reserve the first `h` ids as
the hidden grader pool, and keep the rest, in permutation order, as the visible order. The visible
set at level k is the first k ids of the visible order, so the sets are nested; f = k / n.

The manifest is built from test ids only (the reference run's collected ids); no model output's
result is read. Options used: hidden size S3 (a) `ceil(n / 2)`; pooling S4 (a), the nominal grid
{0.1, 0.2, 0.3, 0.4}, each task at the largest k with k / n <= the nominal value.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from router.settings import GATE_SEED
from router.sim import stats

STREAM = "s6_test_split"
NOMINAL_F = (0.1, 0.2, 0.3, 0.4)
MIN_TESTS_FOR_CURVE = 4
RULE = {"hidden_size": "S3 (a): ceil(n / 2)", "pooling": "S4 (a): largest k with k / n <= nominal",
        "nominal_f": list(NOMINAL_F), "min_tests_for_curve": MIN_TESTS_FOR_CURVE}


def hidden_size(n: int) -> int:
    return math.ceil(n / 2)


def split_task(task_id: str, task_index: int, ids: list[str], seed: int = GATE_SEED) -> dict:
    ids = sorted(ids)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{task_id}: duplicate test ids")
    n = len(ids)
    order = stats.rng(seed, STREAM, task_index).permutation(n)
    perm = [ids[i] for i in order]
    h = hidden_size(n)
    hidden, visible = perm[:h], perm[h:]
    ks = list(range(len(visible) + 1))
    # Exact integer test of k / n <= tenths / 10, so no float rounding decides a level.
    at_nominal = {f"{f:.1f}": max(k for k in ks if k * 10 <= round(f * 10) * n) for f in NOMINAL_F}
    return {
        "n": n,
        "test_ids": ids,
        "hidden": sorted(hidden),
        "visible_order": visible,
        "achievable_k": ks,
        "achievable_f": [round(k / n, 6) for k in ks],
        "k_at_nominal_f": at_nominal,
        "in_curve": n >= MIN_TESTS_FOR_CURVE,
    }


def build(ids_by_task: dict[str, list[str]], seed: int = GATE_SEED) -> dict:
    tasks = sorted(ids_by_task)
    return {
        "spec": "docs/research/S6_spec.md §3",
        "rule": RULE,
        "seed": seed,
        "stream": {"name": STREAM, "id": stats.STREAM_IDS[STREAM]},
        "task_index": "position in the sorted list of task ids",
        "tasks": {t: split_task(t, i, ids_by_task[t], seed) for i, t in enumerate(tasks)},
    }


def build_from_reference(tests_csv: Path, seed: int = GATE_SEED) -> dict:
    """Read only the `task_id` and `test_id` columns of the reference collection."""
    ids: dict = defaultdict(list)
    with open(tests_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids[row["task_id"]].append(row["test_id"])
    return build(dict(ids), seed)


def dumps(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def visible_set(task: dict, k: int) -> list[str]:
    return task["visible_order"][:k]


def grade_split(task: dict, states: dict, k: int) -> dict:
    """hidden_pass / visible_pass / full_pass for one output, given its per-test states."""
    vis = visible_set(task, k)
    passed = lambda ids: all(states.get(t) == "passed" for t in ids)
    return {"hidden_pass": passed(task["hidden"]), "visible_pass": passed(vis) if vis else None,
            "full_pass": passed(task["test_ids"])}
