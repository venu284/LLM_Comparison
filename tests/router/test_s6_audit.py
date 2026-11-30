"""Coverage and consistency checks for the S6 blind prompt-test audit (ruling T2).

The audit file is data/live/task_audit.json; its rule is docs/research/S6_audit_spec.md.
Only the test_ids lists of data/live/test_split.json are read here, through a recursive walk,
so this test does not depend on any other field of that file.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUDIT_PATH = ROOT / "data" / "live" / "task_audit.json"
SPLIT_PATH = ROOT / "data" / "live" / "test_split.json"
SPEC_PATH = ROOT / "docs" / "research" / "S6_audit_spec.md"
VERDICTS = {"stated", "unstated", "ambiguous"}


def _collect_test_ids(node, out):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "test_ids":
                out.extend(value)
            else:
                _collect_test_ids(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_test_ids(item, out)
    return out


@pytest.fixture(scope="module")
def audit():
    return json.loads(AUDIT_PATH.read_text())


@pytest.fixture(scope="module")
def split_ids():
    ids = _collect_test_ids(json.loads(SPLIT_PATH.read_text()), [])
    assert ids, "no test_ids found in test_split.json"
    return ids


def test_rule_points_at_the_spec(audit):
    assert audit["rule"] == "docs/research/S6_audit_spec.md"
    assert SPEC_PATH.exists()


def test_covers_every_split_test_id_exactly_once(audit, split_ids):
    audited = [entry["test_id"] for entry in audit["tests"]]
    duplicates = [test_id for test_id, n in Counter(audited).items() if n > 1]
    assert not duplicates, f"duplicate audit entries: {duplicates[:5]}"
    missing = set(split_ids) - set(audited)
    extra = set(audited) - set(split_ids)
    assert not missing, f"test ids not audited: {sorted(missing)[:5]}"
    assert not extra, f"audit ids not in test_split.json: {sorted(extra)[:5]}"


def test_task_id_matches_test_id_prefix(audit):
    for entry in audit["tests"]:
        assert entry["test_id"].startswith(entry["task_id"] + "::"), entry["test_id"]


def test_verdicts_come_from_the_three_values(audit):
    assert set(audit["verdicts"]) == VERDICTS
    for entry in audit["tests"]:
        assert entry["verdict"] in VERDICTS, entry["test_id"]
    for task_id, summary in audit["tasks"].items():
        assert summary["contract"]["verdict"] in VERDICTS, task_id


def test_evidence_rules(audit):
    for entry in audit["tests"]:
        assert entry["requirement"], entry["test_id"]
        if entry["verdict"] == "stated":
            assert entry["prompt_evidence"], f"stated without prompt_evidence: {entry['test_id']}"
        else:
            assert entry["test_evidence"], f"{entry['verdict']} without test_evidence: {entry['test_id']}"
        if entry["verdict"] == "ambiguous":
            assert entry["note"], f"ambiguous without both readings: {entry['test_id']}"


def test_task_summaries_match_entries(audit):
    by_task = {}
    for entry in audit["tests"]:
        by_task.setdefault(entry["task_id"], []).append(entry["verdict"])
    assert set(by_task) == set(audit["tasks"])
    for task_id, verdicts in by_task.items():
        summary = audit["tasks"][task_id]
        assert summary["n_tests"] == len(verdicts), task_id
        assert summary["n_unstated"] == verdicts.count("unstated"), task_id
        assert summary["n_ambiguous"] == verdicts.count("ambiguous"), task_id


def test_audit_carries_no_split_information(audit):
    # Only the fields the spec defines are allowed, so no split field can ride along.
    assert set(audit) == {"rule", "verdicts", "tests", "tasks"}
    entry_keys = {"task_id", "test_id", "verdict", "requirement", "prompt_evidence", "test_evidence", "note"}
    for entry in audit["tests"]:
        assert set(entry) == entry_keys, entry["test_id"]
    for task_id, summary in audit["tasks"].items():
        assert set(summary) == {"n_tests", "n_unstated", "n_ambiguous", "contract"}, task_id
        assert set(summary["contract"]) <= {"verdict", "imports", "prompt_evidence", "note"}, task_id
