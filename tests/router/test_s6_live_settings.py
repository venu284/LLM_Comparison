"""S6 checkpoint 2 additions (docs/research/S6_spec.md §1.8, §2.2): the live-run settings profile,
the split fields, per-test durations and the stored raw reports. No Docker; the boot program's
argument builder is run with the host's node (our own code, no benchmark or model code)."""

from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
import subprocess

import pytest

from router.experiments import s6_collect
from router.live import results as R
from router.live import sandbox
from router.live import testsplit
from router.settings import BENCHMARK_DIR, REPO_ROOT

BOOT = BENCHMARK_DIR / "s6" / "boot.js"
node = pytest.mark.skipif(shutil.which("node") is None, reason="node not on the host")


def _build_args(test: dict, profile, pw_ms):
    js = (f"const b=require({json.dumps(str(BOOT))});"
          f"try{{console.log(JSON.stringify(b.buildArgs({json.dumps(test)},"
          f"{json.dumps(profile)},{json.dumps(pw_ms)})))}}"
          f"catch(e){{console.log(JSON.stringify({{error:String(e.message)}}))}}")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True, timeout=30)
    return json.loads(out.stdout)


JEST = {"file": "tests/api/API-001.test.js", "runner": "jest"}
PWT = {"file": "tests/css/CSS-012.spec.js", "runner": "playwright"}


# ------------------------------------------------------------------------------------ profiles
@node
def test_live_profile_adds_force_exit_and_playwright_timeout():
    j = _build_args(JEST, "live", 15000)["args"]
    p = _build_args(PWT, "live", 15000)["args"]
    assert "--forceExit" in j
    assert "--timeout=15000" in p
    assert not any(a.startswith("--timeout") for a in j)


@node
def test_p5_profile_is_the_s6_6_command():
    for prof in (None, "p5"):
        j = _build_args(JEST, prof, None)["args"]
        p = _build_args(PWT, prof, None)["args"]
        assert "--forceExit" not in j
        assert not any(a.startswith("--timeout") for a in p)
    assert _build_args(JEST, None, None)["args"] == [
        "tests/api/API-001.test.js", "--runInBand", "--ci", "--json", "--outputFile=/tmp/report.json",
        "--cacheDirectory=/tmp/jest-cache", "--watchman=false"]


@node
def test_live_profile_refuses_a_short_or_missing_timeout():
    assert "error" in _build_args(PWT, "live", None)
    assert "error" in _build_args(PWT, "live", 9999)
    assert "error" in _build_args(JEST, "bogus", None)


def test_limits_validate_the_profile():
    with pytest.raises(ValueError):
        sandbox.Limits(profile="live")
    with pytest.raises(ValueError):
        sandbox.Limits(profile="live", pw_timeout_ms=5000)
    with pytest.raises(ValueError):
        sandbox.Limits(pw_timeout_ms=20000)
    with pytest.raises(ValueError):
        sandbox.Limits(profile="other")
    lim = sandbox.live_limits(20000)
    assert (lim.timeout_s, lim.wall_s, lim.profile, lim.pw_timeout_ms) == (120.0, 180.0, "live", 20000)


def test_p5_payload_has_no_profile_keys_and_live_payload_does():
    p5 = sandbox.payload_for("API-001", "x", sandbox.Limits())
    assert set(p5) == {"task_id", "target", "code", "timeout_s"}
    live = sandbox.payload_for("API-001", "x", sandbox.live_limits(20000))
    assert live["profile"] == "live" and live["pw_timeout_ms"] == 20000


def test_live_run_still_passes_check_args():
    calls = []

    def fake_run(args, **kw):
        calls.append((args, kw))
        return subprocess.CompletedProcess(args, 0, stdout='@@S6RESULT@@{"exit_code": 0}\n', stderr="")

    sandbox.run_code("CSS-012", "x", image="llm-webdev-benchmark:s6-000000000000",
                     limits=sandbox.live_limits(20000), run=fake_run)
    args, kw = calls[0]
    sandbox.check_args(args)
    assert json.loads(kw["input"])["pw_timeout_ms"] == 20000


# ------------------------------------------------------------------------------------ T_PW rule
def _log(tmp_path, durations, sleep=False):
    path = tmp_path / "collection_log.jsonl"
    with open(path, "w") as fh:
        for i in range(65):
            d = durations if i == 0 else {}
            fh.write(json.dumps({"task_id": f"T{i}", "runner": "playwright" if i == 0 else "jest",
                                 "host_sleep_flag": sleep and i == 3, "durations_ms": d}) + "\n")
    return path


def test_pw_timeout_rule(tmp_path):
    d = {f"T0::t{i}": 100.0 for i in range(505)}
    assert s6_collect.pw_timeout(_log(tmp_path, d))["t_pw_s"] == 10        # floor of 10 s
    d["T0::t7"] = 2_100.0
    out = s6_collect.pw_timeout(_log(tmp_path, d))
    assert out["t_pw_s"] == 11 and out["d_max_test"] == "T0::t7"          # ceil(5 x 2.1 s)


def test_pw_timeout_refuses_sleep_and_missing_durations(tmp_path):
    d = {f"T0::t{i}": 100.0 for i in range(505)}
    with pytest.raises(ValueError):
        s6_collect.pw_timeout(_log(tmp_path, d, sleep=True))
    with pytest.raises(ValueError):
        s6_collect.pw_timeout(_log(tmp_path, dict(list(d.items())[:504])))


# ------------------------------------------------------------------------------------ durations
def test_durations_from_jest_and_playwright():
    jest = {"runner": "jest", "report": {"testResults": [{"assertionResults": [
        {"ancestorTitles": ["A"], "title": "x", "status": "passed", "duration": 12},
        {"ancestorTitles": ["A"], "title": "y", "status": "pending"}]}]}}
    assert R.durations_from_result("API-001", jest) == {"API-001::A › x": 12.0}
    pw = {"runner": "playwright", "report": {"suites": [{"title": "f.spec.js", "specs": [], "suites": [
        {"title": "S", "specs": [{"title": "t", "tests": [{"results": [
            {"status": "failed", "duration": 30000}, {"status": "passed", "duration": 800}]}]}]}]}]}}
    assert R.durations_from_result("CSS-010", pw) == {"CSS-010::S › t": 800.0}
    assert R.durations_from_result("X", None) == {}


# ------------------------------------------------------------------------------------ split fields
TASK = {"hidden": ["T::h1", "T::h2", "T::h3"], "visible_order": ["T::v1", "T::v2"],
        "test_ids": ["T::h1", "T::h2", "T::h3", "T::v1", "T::v2"],
        "k_at_nominal_f": {"0.1": 0, "0.2": 1, "0.3": 1, "0.4": 2}}


def test_split_fields_empty_level_is_none_not_true():
    ok = {t: "passed" for t in TASK["test_ids"]}
    f = R.split_fields(TASK, ok)
    assert f == {"hidden_pass": True, "visible_pass_f0.1": None, "visible_pass_f0.2": True,
                 "visible_pass_f0.3": True, "visible_pass_f0.4": True}


def test_split_fields_only_passed_counts():
    st = {t: "passed" for t in TASK["test_ids"]}
    st["T::v2"] = "skipped"
    st["T::h3"] = "error"
    f = R.split_fields(TASK, st)
    assert f["hidden_pass"] is False
    assert f["visible_pass_f0.2"] is True and f["visible_pass_f0.4"] is False
    nothing = R.split_fields(TASK, {})
    assert nothing["hidden_pass"] is False and nothing["visible_pass_f0.2"] is False
    assert nothing["visible_pass_f0.1"] is None


def test_split_fields_from_the_manifest_agree_with_grade_split():
    m = testsplit.load(REPO_ROOT / "data" / "live" / "test_split.json")
    task = m["tasks"]["API-001"]
    st = {t: "passed" for t in task["test_ids"]}
    st[task["visible_order"][0]] = "failed"
    f = R.split_fields(task, st)
    for x, k in task["k_at_nominal_f"].items():
        g = testsplit.grade_split(task, st, k)
        assert f[f"visible_pass_f{x}"] == g["visible_pass"]
        assert f["hidden_pass"] == g["hidden_pass"]


def test_write_collection_with_manifest_fills_split_columns(tmp_path):
    key = {"collection": "c", "task_id": "T", "model_name": "m", "run_number": 1}
    g = R.Graded({t: "passed" for t in TASK["test_ids"]}, {}, 5, ())
    out = R.output_row(key, g, "passed", None, executed=True)
    R.write_collection(tmp_path, [out], R.test_rows(key, g), manifest={"tasks": {"T": TASK}})
    row = next(csv.DictReader(open(tmp_path / "outputs.csv")))
    assert row["hidden_pass"] == "true" and row["visible_pass_f0.1"] == ""
    assert row["visible_pass_f0.4"] == "true"


@pytest.mark.parametrize("name", s6_collect.SPLIT_FIELD_COLLECTIONS)
def test_stored_collections_have_split_fields_and_rebuild_byte_identically(name):
    d = REPO_ROOT / "data" / "live" / name
    m = testsplit.load(REPO_ROOT / "data" / "live" / "test_split.json")
    assert s6_collect.split_field_bytes(d, m) == (d / "outputs.csv").read_bytes()
    header = next(csv.reader(open(d / "outputs.csv")))
    assert list(header) == list(R.OUTPUT_COLUMNS)


def test_stored_split_fields_match_full_pass_logic():
    d = REPO_ROOT / "data" / "live" / "s6_rerun_fixed"
    rows = list(csv.DictReader(open(d / "outputs.csv")))
    for r in rows:
        if r["full_pass"] == "true":
            assert r["hidden_pass"] == "true"
        if r["executed"] == "false":
            assert r["hidden_pass"] == "false"
            assert r["visible_pass_f0.4"] == "false"


# ------------------------------------------------------------------------------------ reports
def test_reports_bytes_are_reproducible_and_sorted():
    a = ({"collection": "c", "task_id": "B", "model_name": "m", "run_number": 1}, {"x": 1})
    b = ({"collection": "c", "task_id": "A", "model_name": "m", "run_number": 1}, None)
    one, two = R.reports_bytes([a, b]), R.reports_bytes([b, a])
    assert one == two
    lines = gzip.decompress(one).decode().splitlines()
    assert [json.loads(l)["key"]["task_id"] for l in lines] == ["A", "B"]
    assert one[4:8] == b"\x00\x00\x00\x00"     # gzip mtime field is zero
