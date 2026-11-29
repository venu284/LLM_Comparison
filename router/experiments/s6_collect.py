"""S6 checkpoint 1 runs (docs/research/S6_spec.md §2.4, §2.5, §3).

    python -m router.experiments.s6_collect reference     # 65 reference solutions -> data/live/s6_reference/
    python -m router.experiments.s6_collect split         # split manifest from the reference test ids
    python -m router.experiments.s6_collect rerun         # S6.6: the 325 stored Phase 5 responses, 2 variants
    python -m router.experiments.s6_collect compare       # re-run vs Phase 5, API-013/CSS-012, RQ1

Every execution goes through the sandbox (`router.live.sandbox`). No model API is called. The Phase 5
snapshot and raw responses are read only; every output is a new file under `data/live/`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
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
def cmd_reference() -> None:
    image = sandbox.ensure_image()
    out_dir = LIVE_DIR / "s6_reference"
    if out_dir.exists():
        sys.exit(f"{out_dir} exists; refusing to overwrite a collection")
    outputs, tests, log, counts = [], [], [], []
    for tid in task_ids():
        key = {"collection": "s6_reference", "task_id": tid, "model_name": "reference", "run_number": 1}
        started = _now()
        res = sandbox.run_code(tid, sandbox.reference_path(tid).read_text(encoding="utf-8"), image=image)
        ids = [R.test_id(tid, p) for p, _ in R.tests_from_result(res)]
        g = R.grade(tid, res, ids)
        fm, rerr = R.classify(res, g)
        outputs.append(R.output_row(key, g, fm, rerr, source="reference", executed=True,
                                    extraction_method="reference", extraction_success=True,
                                    think_stripped=False, image_tag=image))
        tests += R.test_rows(key, g)
        log.append(_log_entry(key, res, started))
        declared = sandbox.task_spec(tid)["test_count"]
        counts.append({"task_id": tid, "declared": declared, "collected": g.collected,
                       "all_passed": fm == "passed", "duplicate_ids": len(g.duplicate_ids)})
        print(f"{tid} declared={declared} collected={g.collected} {fm} {res.get('elapsed_s')}s", flush=True)
    R.write_collection(out_dir, outputs, tests, log)
    with open(out_dir / "reference_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(counts[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(counts)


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
        R.write_collection(out_dir, outputs, tests, log)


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
    R.write_collection(out_dir, outputs, tests, log)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m router.experiments.s6_collect")
    p.add_argument("cmd", choices=["reference", "split", "rerun", "compare", "diag-timeouts"])
    a = p.parse_args(argv)
    if a.cmd == "compare":
        from router.experiments import s6_compare
        s6_compare.main()
    else:
        {"reference": cmd_reference, "split": cmd_split, "rerun": cmd_rerun,
         "diag-timeouts": cmd_diag_timeouts}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.path.insert(1, str(REPO_ROOT / "pipeline"))
    sys.exit(main())
