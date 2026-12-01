"""S6 structured test results and the new run writer (docs/research/S6_spec.md §2).

Replaces `pipeline/components/results_storage.py` for every new run (R5): nothing here touches the
Phase 5 `runs` table or `data/phase5_results.csv`.

- `tests_from_result` reads the Jest or Playwright JSON report that the sandbox returns and gives
  (title path, state) per collected test.
- `grade` puts those against the task's expected test ids (the split manifest) and gives one state
  per expected id, `error` for an expected id the report lacks, and the unexpected extras apart.
- `classify` gives the output's `failure_mode` and `runner_error` class.
- `write_collection` writes `outputs.csv` and `tests.csv` (sorted, no timestamps, durations,
  host paths or failure messages) and `collection_log.jsonl` (the only file with timestamps).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

SEP = " › "
STATES = ("passed", "failed", "skipped", "error")
FAILURE_MODES = ("passed", "tests_failed", "suite_error", "timeout", "runner_error",
                 "extraction_failed", "empty_response", "llm_error")

_JEST = {"passed": "passed", "failed": "failed", "pending": "skipped", "skipped": "skipped",
         "todo": "skipped", "disabled": "skipped", "focused": "passed"}
_PW = {"passed": "passed", "failed": "failed", "timedOut": "failed", "skipped": "skipped",
       "interrupted": "error"}


def test_id(task_id: str, path: Sequence[str]) -> str:
    return f"{task_id}::{SEP.join(path)}"


# ------------------------------------------------------------------------------------ reports
def _jest_tests(report: dict) -> list[tuple[tuple[str, ...], str]]:
    rows = []
    for file_result in report.get("testResults", []):
        for a in file_result.get("assertionResults", []):
            rows.append((tuple(a.get("ancestorTitles", [])) + (a["title"],),
                         _JEST.get(a.get("status"), "error")))
    return rows


def _pw_walk(suite: dict, prefix: tuple[str, ...], rows: list) -> None:
    for spec in suite.get("specs", []):
        for t in spec.get("tests", []):
            results = t.get("results", [])
            status = results[-1].get("status") if results else ("skipped" if t.get("status") == "skipped" else None)
            rows.append((prefix + (spec["title"],), _PW.get(status, "error")))
    for child in suite.get("suites", []):
        _pw_walk(child, prefix + (child["title"],), rows)


def _pw_tests(report: dict) -> list[tuple[tuple[str, ...], str]]:
    rows: list = []
    for file_suite in report.get("suites", []):   # the top-level suite is the file; its title is dropped
        _pw_walk(file_suite, (), rows)
    return rows


def durations_from_result(task_id: str, res: dict | None) -> dict[str, float]:
    """Reported duration in ms per collected test id (Jest `duration`; Playwright: the last
    attempt's `duration`). For the collection log only (spec §2.3, §1.8), never a CSV."""
    report = (res or {}).get("report")
    out: dict[str, float] = {}
    if not report:
        return out
    if res.get("runner") == "playwright":
        def walk(suite, prefix):
            for spec in suite.get("specs", []):
                for t in spec.get("tests", []):
                    rs = t.get("results", [])
                    if rs and rs[-1].get("duration") is not None:
                        out[test_id(task_id, prefix + (spec["title"],))] = float(rs[-1]["duration"])
            for child in suite.get("suites", []):
                walk(child, prefix + (child["title"],))
        for file_suite in report.get("suites", []):
            walk(file_suite, ())
    else:
        for f in report.get("testResults", []):
            for a in f.get("assertionResults", []):
                if a.get("duration") is not None:
                    path = tuple(a.get("ancestorTitles", [])) + (a["title"],)
                    out[test_id(task_id, path)] = float(a["duration"])
    return out


def tests_from_result(res: dict) -> list[tuple[tuple[str, ...], str]]:
    """(title path, state) for every test the report collected, in report order."""
    report = res.get("report")
    if not report:
        return []
    return _pw_tests(report) if res.get("runner") == "playwright" else _jest_tests(report)


def suite_error(res: dict) -> bool:
    """True when the test file failed to load or the reporter recorded a file-level error."""
    report = res.get("report")
    if not report:
        return False
    if res.get("runner") == "playwright":
        return bool(report.get("errors"))
    return any(f.get("testExecError") or (f.get("status") == "failed" and not f.get("assertionResults"))
               for f in report.get("testResults", []))


# ------------------------------------------------------------------------------------ grading
@dataclass(frozen=True)
class Graded:
    states: dict            # expected test id -> state
    unexpected: dict        # collected test id not in the expected list -> state
    collected: int          # tests the reporter returned
    duplicate_ids: tuple    # collected ids that occurred more than once


def grade(task_id: str, res: dict | None, expected: Sequence[str]) -> Graded:
    collected = tests_from_result(res) if res else []
    seen: dict = {}
    dups = []
    for path, state in collected:
        tid = test_id(task_id, path)
        if tid in seen:
            dups.append(tid)
        seen[tid] = state
    states = {tid: seen.get(tid, "error") for tid in expected}
    unexpected = {tid: s for tid, s in seen.items() if tid not in set(expected)}
    return Graded(states, unexpected, len(collected), tuple(sorted(set(dups))))


def classify(res: dict | None, graded: Graded) -> tuple[str, str | None]:
    """(failure_mode, runner_error class) for an executed output (§2.2)."""
    if res is None:
        return "runner_error", "not_run"
    if res.get("host_timeout"):
        return "timeout", "host_timeout"
    if res.get("boot_error"):
        return "runner_error", "boot"
    if res.get("timed_out") and not graded.collected:
        return "timeout", "timeout"
    hung = "did_not_exit" if res.get("timed_out") else None
    if graded.collected == 0:
        return "suite_error", "suite_load" if suite_error(res) else "no_tests_collected"
    if graded.states and all(s == "passed" for s in graded.states.values()):
        return "passed", hung
    if suite_error(res) and not any(s in ("passed", "failed") for s in graded.states.values()):
        return "suite_error", "suite_load"
    return "tests_failed", hung


# ------------------------------------------------------------------------------------ writer
OUTPUT_KEY = ("collection", "task_id", "model_name", "run_number")
OUTPUT_COLUMNS = OUTPUT_KEY + (
    "source", "extraction_method", "extraction_success", "think_stripped", "executed",
    "tests_expected", "tests_collected", "tests_unexpected", "n_passed", "n_failed", "n_skipped",
    "n_error", "full_pass", "hidden_pass", "visible_pass_f0.1", "visible_pass_f0.2",
    "visible_pass_f0.3", "visible_pass_f0.4", "failure_mode", "runner_error", "llm_error",
    "image_tag", "reused_from")
SPLIT_COLUMNS = ("hidden_pass", "visible_pass_f0.1", "visible_pass_f0.2", "visible_pass_f0.3",
                 "visible_pass_f0.4")
TEST_COLUMNS = OUTPUT_KEY + ("test_id", "state", "expected")


def output_row(key: dict, graded: Graded | None, failure_mode: str, runner_error: str | None,
               **fields) -> dict:
    counts = {s: 0 for s in STATES}
    if graded:
        for s in graded.states.values():
            counts[s] += 1
    row = dict(key)
    row.update(fields)
    row.update(
        tests_expected=len(graded.states) if graded else fields.get("tests_expected", 0),
        tests_collected=graded.collected if graded else 0,
        tests_unexpected=len(graded.unexpected) if graded else 0,
        n_passed=counts["passed"], n_failed=counts["failed"], n_skipped=counts["skipped"],
        n_error=counts["error"],
        full_pass=bool(graded and graded.states and counts["passed"] == len(graded.states)),
        failure_mode=failure_mode, runner_error=runner_error or "")
    return {c: row.get(c, "") for c in OUTPUT_COLUMNS}


def split_fields(task: dict, states: dict) -> dict:
    """The spec §2.2 split fields for one output from its per-test states and the task's manifest
    entry. Only `passed` counts. A nominal level with no visible test (k = 0) is None, never true."""
    passed = lambda ids: all(states.get(t) == "passed" for t in ids)
    out = {"hidden_pass": passed(task["hidden"])}
    for f, k in sorted(task["k_at_nominal_f"].items()):
        out[f"visible_pass_f{f}"] = passed(task["visible_order"][:k]) if k else None
    return out


def add_split_fields(outputs: Iterable[dict], tests: Iterable[dict], manifest: dict) -> list[dict]:
    """Fill the split fields of each output row from the expected test rows (pure function of
    `tests.csv` and the manifest). An output with no test rows gets hidden_pass = false."""
    states: dict = {}
    for t in tests:
        if str(t["expected"]).lower() == "true":
            states.setdefault(tuple(str(t[k]) for k in OUTPUT_KEY), {})[t["test_id"]] = t["state"]
    out = []
    for o in outputs:
        task = manifest["tasks"][o["task_id"]]
        o = dict(o)
        o.update(split_fields(task, states.get(tuple(str(o[k]) for k in OUTPUT_KEY), {})))
        out.append(o)
    return out


def test_rows(key: dict, graded: Graded) -> list[dict]:
    rows = [dict(key, test_id=t, state=s, expected=True) for t, s in graded.states.items()]
    rows += [dict(key, test_id=t, state=s, expected=False) for t, s in graded.unexpected.items()]
    return [{c: r[c] for c in TEST_COLUMNS} for r in rows]


def _csv_bytes(rows: Iterable[dict], columns: Sequence[str], sort_key: Sequence[str]) -> bytes:
    rows = sorted(rows, key=lambda r: tuple(str(r[k]) for k in sort_key))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("true" if v is True else "false" if v is False else "" if v is None else v)
                    for k, v in r.items()})
    return buf.getvalue().encode("utf-8")


def write_collection(out_dir: Path, outputs: Iterable[dict], tests: Iterable[dict],
                     log: Iterable[dict] = (), manifest: dict | None = None,
                     reports: Iterable[tuple[dict, dict | None]] = ()) -> None:
    """Write the collection's files. The two CSVs are byte-reproducible from the same inputs.
    With a split manifest the split fields are filled (spec §2.2); with reports, the raw reporter
    JSON is stored as reports.jsonl.gz (spec §1.8)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tests = list(tests)
    if manifest is not None:
        outputs = add_split_fields(outputs, tests, manifest)
    reports = list(reports)
    if reports:
        (out_dir / "reports.jsonl.gz").write_bytes(reports_bytes(reports))
    (out_dir / "outputs.csv").write_bytes(
        _csv_bytes(outputs, OUTPUT_COLUMNS, OUTPUT_KEY))
    (out_dir / "tests.csv").write_bytes(
        _csv_bytes(tests, TEST_COLUMNS, OUTPUT_KEY + ("test_id",)))
    log = list(log)
    if log:
        with open(out_dir / "collection_log.jsonl", "a", encoding="utf-8") as fh:
            for entry in log:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")


def reports_bytes(reports: Iterable[tuple[dict, dict | None]]) -> bytes:
    """gzip of one JSON line per output, {key, report}, sorted by key, mtime 0: byte-reproducible."""
    lines = sorted(json.dumps({"key": {k: key[k] for k in OUTPUT_KEY}, "report": rep},
                              sort_keys=True, ensure_ascii=False)
                   for key, rep in reports)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        gz.write(("\n".join(lines) + "\n").encode("utf-8"))
    return buf.getvalue()


def read_reports(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]
