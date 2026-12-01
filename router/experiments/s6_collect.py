"""S6 checkpoint 1 runs (docs/research/S6_spec.md §2.4, §2.5, §3).

    python -m router.experiments.s6_collect reference     # 65 reference solutions -> data/live/s6_reference/
    python -m router.experiments.s6_collect split         # split manifest from the reference test ids
    python -m router.experiments.s6_collect rerun         # S6.6: the 325 stored Phase 5 responses, 2 variants
    python -m router.experiments.s6_collect compare       # re-run vs Phase 5, API-013/CSS-012, RQ1
    python -m router.experiments.s6_collect split-fields  # add hidden_pass / visible_pass_f<x> (§2.2)
    python -m router.experiments.s6_collect reference-timing  # §1.8: references, p5, durations
    python -m router.experiments.s6_collect pw-timeout    # §1.8: T_PW from the timing run
    python -m router.experiments.s6_collect reference-live    # §1.8: references under the live profile

Every execution goes through the sandbox (`router.live.sandbox`). No model API is called. The Phase 5
snapshot and raw responses are read only; every output is a new file under `data/live/`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import sys
from pathlib import Path

from router.live import results as R
from router.live import sandbox
from router.settings import BENCHMARK_DIR, EXTERNAL_DIR, PHASE5_CSV, REPO_ROOT

LIVE_DIR = REPO_ROOT / "data" / "live"
RAW_RESPONSES = EXTERNAL_DIR / "phase5" / "raw_responses.jsonl"
VARIANTS = {"s6_rerun_p5extract": False, "s6_rerun_fixed": True}   # collection -> strip <think>
MSG_CHARS = 2000


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def task_ids() -> list[str]:
    return sorted(p.stem for p in (BENCHMARK_DIR / "tasks").glob("*/*.json"))


def _failure_messages(res: dict) -> list[str]:
    rep = res.get("report") or {}
    out = []
    for f in rep.get("testResults", []):
        for a in f.get("assertionResults", []):
            out += [m[:MSG_CHARS] for m in a.get("failureMessages", [])]
        if f.get("message"):
            out.append(f["message"][:MSG_CHARS])
    for e in rep.get("errors", []):
        out.append(str(e.get("message", e))[:MSG_CHARS])
    return out


def _log_entry(key: dict, res: dict | None, started: str, **extra) -> dict:
    res = res or {}
    return dict(key, started_utc=started, ended_utc=_now(),
                elapsed_s=res.get("elapsed_s"), container_s=res.get("container_s"),
                exit_code=res.get("exit_code"), timed_out=res.get("timed_out"),
                host_timeout=res.get("host_timeout"), boot_error=res.get("boot_error"),
                test_file=res.get("test_file"), runner=res.get("runner"),
                stdout_tail=res.get("stdout_tail"), stderr_tail=res.get("stderr_tail"),
                failure_messages=_failure_messages(res), **extra)


# ------------------------------------------------------------------------------------ reference
SLEEP_FLAG_S = 5.0     # spec §1.8: elapsed_s above container_s by more than this = host sleep
PW_TIMEOUT_FILE = LIVE_DIR / "s6_reference_timing" / "pw_timeout.json"


def cmd_reference(collection: str = "s6_reference", limits: sandbox.Limits = sandbox.Limits(),
                  manifest: dict | None = None, store: bool = False) -> list[dict]:
    """The 65 reference solutions through the sandbox. With a manifest, the expected ids are the
    manifest's (spec §1.8: the live rerun must collect exactly them); otherwise the collected ids.
    With `store`, the log gets per-test durations and the raw reports are kept (spec §1.8)."""
    image = sandbox.ensure_image()
    out_dir = LIVE_DIR / collection
    if out_dir.exists():
        sys.exit(f"{out_dir} exists; refusing to overwrite a collection")
    outputs, tests, log, counts, reports = [], [], [], [], []
    for tid in task_ids():
        key = {"collection": collection, "task_id": tid, "model_name": "reference", "run_number": 1}
        started = _now()
        res = sandbox.run_code(tid, sandbox.reference_path(tid).read_text(encoding="utf-8"),
                               image=image, limits=limits)
        collected = [R.test_id(tid, p) for p, _ in R.tests_from_result(res)]
        ids = manifest["tasks"][tid]["test_ids"] if manifest else collected
        g = R.grade(tid, res, ids)
        fm, rerr = R.classify(res, g)
        outputs.append(R.output_row(key, g, fm, rerr, source="reference", executed=True,
                                    extraction_method="reference", extraction_success=True,
                                    think_stripped=False, image_tag=image))
        tests += R.test_rows(key, g)
        sleep = (res.get("elapsed_s") or 0) - (res.get("container_s") or 0) > SLEEP_FLAG_S
        extra = {}
        if store:
            extra = dict(profile=limits.profile, pw_timeout_ms=limits.pw_timeout_ms,
                         args=res.get("args"), host_sleep_flag=sleep,
                         durations_ms=R.durations_from_result(tid, res))
            reports.append((key, res.get("report")))
        log.append(_log_entry(key, res, started, **extra))
        declared = sandbox.task_spec(tid)["test_count"]
        row = {"task_id": tid, "declared": declared, "collected": g.collected,
               "all_passed": fm == "passed", "duplicate_ids": len(g.duplicate_ids)}
        if manifest:
            row.update(ids_equal_manifest=sorted(collected) == sorted(ids),
                       unexpected=len(g.unexpected))
        counts.append(row)
        print(f"{tid} declared={declared} collected={g.collected} {fm} {res.get('elapsed_s')}s"
              f"{' SLEEP' if sleep else ''}", flush=True)
    R.write_collection(out_dir, outputs, tests, log, manifest=manifest, reports=reports)
    with open(out_dir / "reference_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(counts[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(counts)
    return counts


def cmd_reference_timing() -> None:
    from router.live import testsplit
    cmd_reference("s6_reference_timing", sandbox.Limits(),
                  manifest=testsplit.load(LIVE_DIR / "test_split.json"), store=True)


def pw_timeout(log_path: Path) -> dict:
    """Spec §1.8: T_PW = max(10 s, ceil(5 x d_max)) over all reference tests' reported durations.
    Refuses a log with a host-sleep flag or a missing duration."""
    import math
    log = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(log) != 65:
        raise ValueError(f"{len(log)} log entries, expected 65")
    flagged = [e["task_id"] for e in log if e.get("host_sleep_flag")]
    if flagged:
        raise ValueError(f"host-sleep flag on {flagged}; repeat the run (spec §1.8)")
    d = {t: ms for e in log for t, ms in (e.get("durations_ms") or {}).items()}
    pw = {t: ms for e in log if e.get("runner") == "playwright"
          for t, ms in (e.get("durations_ms") or {}).items()}
    if len(d) != 505:
        raise ValueError(f"{len(d)} durations, expected 505")
    top = max(d, key=d.get)
    pw_top = max(pw, key=pw.get)
    t_pw_s = max(10, math.ceil(5 * d[top] / 1000))
    return {"rule": "T_PW = max(10 s, ceil(5 x d_max)), d_max over all 505 reference tests",
            "n_tests": len(d), "d_max_ms": d[top], "d_max_test": top,
            "playwright_d_max_ms": pw[pw_top], "playwright_d_max_test": pw_top,
            "t_pw_s": t_pw_s, "t_pw_ms": t_pw_s * 1000}


def cmd_pw_timeout() -> None:
    if PW_TIMEOUT_FILE.exists():
        sys.exit(f"{PW_TIMEOUT_FILE} exists")
    out = pw_timeout(LIVE_DIR / "s6_reference_timing" / "collection_log.jsonl")
    PW_TIMEOUT_FILE.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, sort_keys=True))


def live_limits() -> sandbox.Limits:
    return sandbox.live_limits(json.loads(PW_TIMEOUT_FILE.read_text(encoding="utf-8"))["t_pw_ms"])


def cmd_reference_live() -> None:
    from router.live import testsplit
    counts = cmd_reference("s6_reference_live", live_limits(),
                           manifest=testsplit.load(LIVE_DIR / "test_split.json"), store=True)
    bad = [c["task_id"] for c in counts if not (c["all_passed"] and c["ids_equal_manifest"])]
    print("live reference:", 65 - len(bad), "of 65 pass with the manifest's ids;",
          "failing:", bad or "none")


SPLIT_FIELD_COLLECTIONS = ("s6_reference", "s6_rerun_p5extract", "s6_rerun_fixed",
                           "s6_diag_long_timeout")


def split_field_bytes(out_dir: Path, manifest: dict) -> bytes:
    """Spec §2.2: outputs.csv with the split fields, rebuilt from the collection's own tests.csv and
    the manifest, with no execution. Raises if any other column would change."""
    with open(out_dir / "outputs.csv", encoding="utf-8") as fh:
        outputs = list(csv.DictReader(fh))
    with open(out_dir / "tests.csv", encoding="utf-8") as fh:
        tests = list(csv.DictReader(fh))
    new = R._csv_bytes(R.add_split_fields(outputs, tests, manifest), R.OUTPUT_COLUMNS, R.OUTPUT_KEY)
    old_cols = [c for c in R.OUTPUT_COLUMNS if c not in R.SPLIT_COLUMNS]
    keep = lambda rows: sorted([r.get(c, "") for c in old_cols] for r in rows)
    if keep(csv.DictReader(io.StringIO(new.decode("utf-8")))) != keep(outputs):
        raise ValueError(f"{out_dir.name}: a non-split column changed")
    return new


def cmd_split_fields() -> None:
    from router.live import testsplit
    manifest = testsplit.load(LIVE_DIR / "test_split.json")
    for name in SPLIT_FIELD_COLLECTIONS:
        d = LIVE_DIR / name
        (d / "outputs.csv").write_bytes(split_field_bytes(d, manifest))
        print(name, "split fields written")


# ------------------------------------------------------------------------------------ split
def cmd_split() -> None:
    from router.live import testsplit

    path = LIVE_DIR / "test_split.json"
    if path.exists():
        sys.exit(f"{path} exists; a rebuild needs a ruling and a change-log entry")
    data = testsplit.build_from_reference(LIVE_DIR / "s6_reference" / "tests.csv")
    raw = testsplit.dumps(data)
    path.write_bytes(raw)
    print(path, hashlib.sha256(raw).hexdigest())


# ------------------------------------------------------------------------------------ rerun
def _phase5_rows() -> list[dict]:
    rows = [json.loads(l) for l in RAW_RESPONSES.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 325, len(rows)
    return rows


def cmd_rerun() -> None:
    from components.code_extractor import CodeExtractor
    from router.live import testsplit

    manifest = testsplit.load(LIVE_DIR / "test_split.json")
    image = sandbox.ensure_image()
    done: dict = {}            # code sha256 -> (collection, res) for byte-identical extractions
    for collection, strip in VARIANTS.items():
        out_dir = LIVE_DIR / collection
        if out_dir.exists():
            sys.exit(f"{out_dir} exists; refusing to overwrite a collection")
        extractor = CodeExtractor(strip_think=strip)
        outputs, tests, log = [], [], []
        for row in _phase5_rows():
            tid = row["task_id"]
            key = {"collection": collection, "task_id": tid, "model_name": row["model_name"],
                   "run_number": row["run_number"]}
            expected = manifest["tasks"][tid]["test_ids"]
            ext = sandbox.task_spec(tid)["expected_output"]["extension"]
            ex = extractor.extract(row["raw_response"] or "", tid, row["model_name"], ext)
            common = dict(source="phase5_raw_responses", extraction_method=ex.method,
                          extraction_success=ex.success, think_stripped=ex.think_stripped,
                          image_tag=image)
            if not ex.success:
                fm = "empty_response" if not (row["raw_response"] or "").strip() else "extraction_failed"
                g = R.grade(tid, None, expected)
                outputs.append(R.output_row(key, g, fm, None, executed=False, **common))
                tests += R.test_rows(key, g)
                log.append(dict(key, started_utc=_now(), executed=False,
                                failure_reason=ex.failure_reason))
                continue
            digest = hashlib.sha256(f"{tid}\0{ex.code}".encode()).hexdigest()
            started = _now()
            reused = None
            # Reuse only across variants (spec §2.5): the fixed extractor's run reuses the Phase 5
            # extractor's execution when the extracted code is byte-identical.
            if digest in done and done[digest][0] != collection:
                reused, res = done[digest]
            else:
                res = sandbox.run_code(tid, ex.code, image=image)
                done[digest] = (collection, res)
            g = R.grade(tid, res, expected)
            fm, rerr = R.classify(res, g)
            outputs.append(R.output_row(key, g, fm, rerr, executed=True,
                                        reused_from=reused or "", **common))
            tests += R.test_rows(key, g)
            log.append(_log_entry(key, None if reused else res, started, executed=True,
                                  reused_from=reused, code_sha256=digest))
            print(f"{collection} {tid} {row['model_name']} {fm} {g.collected}/{len(expected)}"
                  f"{' (reused)' if reused else ''}", flush=True)
        extractor.cleanup()
        R.write_collection(out_dir, outputs, tests, log, manifest=manifest)


def cmd_diag_timeouts() -> None:
    """Diagnostic, not a result collection: the outputs whose run hit the 120 s limit with no
    report, re-run once with a 600 s limit, to see what they collect given time (§2.5, the
    API-013/CSS-012 question). Phase 5 extractor; written to `s6_diag_long_timeout`."""
    from components.code_extractor import CodeExtractor
    from router.live import testsplit

    manifest = testsplit.load(LIVE_DIR / "test_split.json")
    src = __import__("pandas").read_csv(LIVE_DIR / "s6_rerun_p5extract" / "outputs.csv")
    todo = src[(src.failure_mode == "timeout")][["task_id", "model_name", "run_number"]]
    want = {tuple(r) for r in todo.itertuples(index=False)}
    out_dir = LIVE_DIR / "s6_diag_long_timeout"
    if out_dir.exists():
        sys.exit(f"{out_dir} exists")
    image = sandbox.ensure_image()
    limits = sandbox.Limits(timeout_s=600.0, wall_s=700.0)
    extractor = CodeExtractor(strip_think=False)
    outputs, tests, log = [], [], []
    for row in _phase5_rows():
        k = (row["task_id"], row["model_name"], row["run_number"])
        if k not in want:
            continue
        tid = row["task_id"]
        key = {"collection": "s6_diag_long_timeout", "task_id": tid, "model_name": row["model_name"],
               "run_number": row["run_number"]}
        ex = extractor.extract(row["raw_response"], tid, row["model_name"],
                               sandbox.task_spec(tid)["expected_output"]["extension"])
        started = _now()
        res = sandbox.run_code(tid, ex.code, image=image, limits=limits)
        g = R.grade(tid, res, manifest["tasks"][tid]["test_ids"])
        fm, rerr = R.classify(res, g)
        outputs.append(R.output_row(key, g, fm, rerr, source="phase5_raw_responses", executed=True,
                                    extraction_method=ex.method, extraction_success=ex.success,
                                    think_stripped=False, image_tag=image))
        tests += R.test_rows(key, g)
        log.append(_log_entry(key, res, started, executed=True, timeout_s=limits.timeout_s))
        print(f"{tid} {row['model_name']} {fm} {rerr} {g.collected} {res.get('container_s')}s", flush=True)
    extractor.cleanup()
    R.write_collection(out_dir, outputs, tests, log, manifest=manifest)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m router.experiments.s6_collect")
    p.add_argument("cmd", choices=["reference", "split", "rerun", "compare", "diag-timeouts",
                                   "split-fields", "reference-timing", "pw-timeout",
                                   "reference-live"])
    a = p.parse_args(argv)
    if a.cmd == "compare":
        from router.experiments import s6_compare
        s6_compare.main()
    else:
        {"reference": cmd_reference, "split": cmd_split, "rerun": cmd_rerun,
         "diag-timeouts": cmd_diag_timeouts, "split-fields": cmd_split_fields,
         "reference-timing": cmd_reference_timing, "pw-timeout": cmd_pw_timeout,
         "reference-live": cmd_reference_live}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.path.insert(1, str(REPO_ROOT / "pipeline"))
    sys.exit(main())
