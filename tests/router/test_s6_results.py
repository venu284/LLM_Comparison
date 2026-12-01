"""S6 structured results (docs/research/S6_spec.md §2): reporter parsing, stable ids, states,
failure modes, and byte-reproducible files. Built from canned reporter output; no Docker."""

from __future__ import annotations

from router.live import results as R

JEST_OK = {
    "runner": "jest", "exit_code": 0, "timed_out": False,
    "report": {"testResults": [{"status": "passed", "assertionResults": [
        {"ancestorTitles": ["API-001: Health"], "title": "returns 200", "status": "passed",
         "duration": 12, "failureMessages": []},
        {"ancestorTitles": ["API-001: Health", "body"], "title": "has status ok", "status": "failed",
         "duration": 3, "failureMessages": ["Expected ... at /benchmark/tests/api/API-001.test.js:9"]},
        {"ancestorTitles": ["API-001: Health"], "title": "later", "status": "pending"},
        {"ancestorTitles": ["API-001: Health"], "title": "todo one", "status": "todo"},
    ]}]},
}
JEST_LOAD_ERROR = {
    "runner": "jest", "exit_code": 1, "timed_out": False,
    "report": {"testResults": [{"status": "failed", "assertionResults": [],
                                "testExecError": {"message": "Cannot find module"},
                                "message": "Test suite failed to run"}]},
}
PW = {
    "runner": "playwright", "exit_code": 1, "timed_out": False,
    "report": {"errors": [], "suites": [{"title": "CSS-012.spec.js", "file": "CSS-012.spec.js", "specs": [],
               "suites": [{"title": "CSS-012: Accordion", "specs": [
                   {"title": "opens", "tests": [{"status": "expected", "results": [{"status": "passed", "duration": 5}]}]},
                   {"title": "closes", "tests": [{"status": "unexpected", "results": [{"status": "timedOut"}]}]},
                   {"title": "keys", "tests": [{"status": "skipped", "results": [{"status": "skipped"}]}]},
               ], "suites": []}]}]},
}


def ids(task, res):
    return [R.test_id(task, p) for p, _ in R.tests_from_result(res)]


def test_jest_ids_and_states():
    rows = R.tests_from_result(JEST_OK)
    assert rows == [(("API-001: Health", "returns 200"), "passed"),
                    (("API-001: Health", "body", "has status ok"), "failed"),
                    (("API-001: Health", "later"), "skipped"),
                    (("API-001: Health", "todo one"), "skipped")]
    assert ids("API-001", JEST_OK)[1] == "API-001::API-001: Health › body › has status ok"


def test_playwright_ids_drop_the_file_suite_and_map_timeouts_to_failed():
    rows = R.tests_from_result(PW)
    assert rows == [(("CSS-012: Accordion", "opens"), "passed"),
                    (("CSS-012: Accordion", "closes"), "failed"),
                    (("CSS-012: Accordion", "keys"), "skipped")]


def test_ids_carry_no_path_duration_or_line():
    for tid in ids("API-001", JEST_OK) + ids("CSS-012", PW):
        assert "/" not in tid and ".js" not in tid and ":9" not in tid


def test_grade_marks_missing_expected_as_error_and_keeps_unexpected_apart():
    expected = ids("API-001", JEST_OK)[:2] + ["API-001::API-001: Health › never ran"]
    g = R.grade("API-001", JEST_OK, expected)
    assert g.states[expected[2]] == "error"
    assert g.states[expected[0]] == "passed" and g.states[expected[1]] == "failed"
    assert set(g.unexpected) == set(ids("API-001", JEST_OK)[2:])
    assert g.collected == 4 and g.duplicate_ids == ()


def test_grade_reports_duplicates():
    dup = {"runner": "jest", "report": {"testResults": [{"assertionResults": [
        {"ancestorTitles": ["a"], "title": "x", "status": "passed"},
        {"ancestorTitles": ["a"], "title": "x", "status": "failed"}]}]}}
    assert R.grade("T", dup, []).duplicate_ids == ("T::a › x",)


def test_failure_modes():
    exp = ids("API-001", JEST_OK)
    g = R.grade("API-001", JEST_OK, exp)
    assert R.classify(JEST_OK, g) == ("tests_failed", None)
    ok = R.grade("API-001", JEST_OK, exp[:1])
    assert R.classify(JEST_OK, ok) == ("passed", None)
    hung = dict(JEST_OK, timed_out=True)
    assert R.classify(hung, ok) == ("passed", "did_not_exit")
    le = R.grade("API-001", JEST_LOAD_ERROR, exp)
    assert le.collected == 0 and set(le.states.values()) == {"error"}
    assert R.classify(JEST_LOAD_ERROR, le) == ("suite_error", "suite_load")
    to = {"runner": "jest", "timed_out": True, "report": None}
    assert R.classify(to, R.grade("API-001", to, exp)) == ("timeout", "timeout")
    assert R.classify({"host_timeout": True}, R.grade("API-001", None, exp)) == ("timeout", "host_timeout")
    assert R.classify({"boot_error": "x"}, R.grade("API-001", None, exp)) == ("runner_error", "boot")
    assert R.classify(None, R.grade("API-001", None, exp)) == ("runner_error", "not_run")


def test_a_skipped_expected_test_is_not_a_pass():
    exp = [ids("API-001", JEST_OK)[0], ids("API-001", JEST_OK)[2]]
    g = R.grade("API-001", JEST_OK, exp)
    assert R.classify(JEST_OK, g)[0] == "tests_failed"
    row = R.output_row({"collection": "c", "task_id": "API-001", "model_name": "m", "run_number": 1},
                       g, "tests_failed", None)
    assert row["full_pass"] is False and row["n_skipped"] == 1


def _write(tmp, order):
    key = lambda t, m: {"collection": "c", "task_id": t, "model_name": m, "run_number": 1}
    outs, tests = [], []
    items = [("API-001", "b", JEST_OK), ("API-001", "a", JEST_OK), ("CSS-012", "a", PW)]
    for t, m, res in (items if order else items[::-1]):
        g = R.grade(t, res, ids(t, res))
        fm, re_ = R.classify(res, g)
        outs.append(R.output_row(key(t, m), g, fm, re_, source="x", executed=True))
        tests += R.test_rows(key(t, m), g)
    R.write_collection(tmp, outs, tests, log=[{"ts": "2026-11-29T00:00:00Z"}])
    return (tmp / "outputs.csv").read_bytes(), (tmp / "tests.csv").read_bytes()


def test_writer_is_byte_reproducible_and_carries_no_timestamp_or_message(tmp_path):
    a = _write(tmp_path / "a", True)
    b = _write(tmp_path / "b", False)
    assert a == b
    text = (a[0] + a[1]).decode()
    assert "2026" not in text and "Expected" not in text and "/benchmark" not in text
    assert "duration" not in text
    assert (tmp_path / "a" / "collection_log.jsonl").read_text().count("2026-11-29") == 1
