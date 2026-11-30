"""S6 pilot replay and DP3 (S6 spec §8 "Replay", §10.6-§10.7). Reads only the cache.

    python -m router.experiments.s6_pilot score [--out s6_pilot]   # cache -> sandbox -> outputs
    python -m router.experiments.s6_pilot dp3   [--out s6_pilot]   # outputs.csv -> dp3.json

Only the 20 pilot task ids are read (P8's seal): every cache key is computed from the pilot cell's
identity, so no sealed file is ever opened, and any other task id is refused.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import pandas as pd

from router.experiments import s6_live as L
from router.live import cache as C
from router.live import dp3 as D
from router.live import gateway as G
from router.live import registry
from router.live import results as R
from router.live import sandbox
from router.settings import REPO_ROOT

LIVE_DIR = REPO_ROOT / "data" / "live"
CELL_COLUMNS = ("model_id", "task_id", "run_index", "key", "returned_model", "tokens_in",
                "tokens_out", "thoughts_tokens", "cost_usd", "notional_cost_usd", "finish",
                "truncated_output", "response_chars")


class SealViolation(Exception):
    pass


def pilot_cells(pilot: list[str], st: dict, tasks: list[str] | None = None):
    """(model, task, run, key) for every pilot cell. `tasks` outside the pilot draw are refused."""
    tasks = list(pilot) if tasks is None else list(tasks)
    outside = sorted(set(tasks) - set(pilot))
    if outside:
        raise SealViolation(f"task ids outside the pilot draw: {outside}")
    out = []
    for mid in registry.ALL:
        m = L.model(mid, st)
        for t in sorted(tasks):
            prompt = L.prompt_of(t)
            for r in L.RUNS:
                out.append((m, t, r, C.cache_key(G.ident(m, prompt, t, r, st["cap"]))))
    return out


def load(cache: C.Cache, cells) -> list[tuple]:
    got = []
    for m, t, r, key in cells:
        e = cache.get(key)
        if e is not None:
            if e["ident"]["task_id"] != t or e["key"] != key:
                raise ValueError(f"cache entry {key} does not match its cell")
            got.append((m, t, r, key, e))
    return got


def _csv(rows, cols) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(cols), lineterminator="\n")
    w.writeheader()
    for r in sorted(rows, key=lambda r: (r["model_id"], r["task_id"], r["run_index"])):
        w.writerow({k: ("true" if v is True else "false" if v is False else v) for k, v in r.items()})
    return buf.getvalue().encode("utf-8")


def cmd_score(out: str = "s6_pilot", cache: C.Cache | None = None) -> None:
    sys.path.insert(1, str(REPO_ROOT / "pipeline"))
    from components.code_extractor import CodeExtractor
    from router.experiments.s6_collect import _log_entry, _now, live_limits
    from router.live import testsplit

    out_dir = LIVE_DIR / out
    if out_dir.exists():
        sys.exit(f"{out_dir} exists; refusing to overwrite a collection")
    st, pilot = L.settings(), L.pilot_tasks()
    cache = cache or C.Cache()
    manifest = testsplit.load(LIVE_DIR / "test_split.json")
    limits = live_limits()
    image = sandbox.ensure_image()
    extractor = CodeExtractor(strip_think=True)
    outputs, tests, log, reports, cells = [], [], [], [], []
    for m, t, r, key, e in load(cache, pilot_cells(pilot, st)):
        p = G.parse(m.provider, e["response"])
        meta = e["meta"]
        cells.append({"model_id": m.model_id, "task_id": t, "run_index": r, "key": key,
                      "returned_model": p.returned_model, "tokens_in": p.tokens_in,
                      "tokens_out": p.tokens_out, "thoughts_tokens": p.thoughts,
                      "cost_usd": meta["cost_usd"], "notional_cost_usd": meta["notional_cost_usd"],
                      "finish": p.finish, "truncated_output": p.truncated,
                      "response_chars": len(p.text)})
        k = {"collection": out, "task_id": t, "model_name": m.model_id, "run_number": r}
        expected = manifest["tasks"][t]["test_ids"]
        ext = sandbox.task_spec(t)["expected_output"]["extension"]
        ex = extractor.extract(p.text or "", t, m.model_id, ext)
        common = dict(source="s6_live_cache", extraction_method=ex.method,
                      extraction_success=ex.success, think_stripped=ex.think_stripped,
                      image_tag=image, llm_error="truncated_output" if p.truncated else "")
        if not ex.success:
            fm = "empty_response" if not (p.text or "").strip() else "extraction_failed"
            g = R.grade(t, None, expected)
            outputs.append(R.output_row(k, g, fm, None, executed=False, **common))
            tests += R.test_rows(k, g)
            log.append(dict(k, started_utc=_now(), executed=False, cache_key=key,
                            failure_reason=ex.failure_reason))
            print(f"{m.model_id} {t} r{r} {fm}", flush=True)
            continue
        started = _now()
        res = sandbox.run_code(t, ex.code, image=image, limits=limits)
        g = R.grade(t, res, expected)
        fm, rerr = R.classify(res, g)
        outputs.append(R.output_row(k, g, fm, rerr, executed=True, **common))
        tests += R.test_rows(k, g)
        reports.append((k, res.get("report")))
        log.append(_log_entry(k, res, started, executed=True, cache_key=key, args=res.get("args")))
        print(f"{m.model_id} {t} r{r} {fm} {g.collected}/{len(expected)}", flush=True)
    extractor.cleanup()
    R.write_collection(out_dir, outputs, tests, log, manifest=manifest, reports=reports)
    (out_dir / "cells.csv").write_bytes(_csv(cells, CELL_COLUMNS))


def frame(out_dir: Path) -> pd.DataFrame:
    o = pd.read_csv(out_dir / "outputs.csv", dtype=str, keep_default_na=False)
    return pd.DataFrame({"model": o.model_name, "task_id": o.task_id,
                         "run": o.run_number.astype(int),
                         "hidden_pass": o.hidden_pass == "true",
                         "full_pass": o.full_pass == "true"})


def dp3_bytes(out_dir: Path) -> bytes:
    df = frame(out_dir)
    pilot = set(L.pilot_tasks())
    if not set(df.task_id) <= pilot:
        raise SealViolation("outputs hold a task outside the pilot draw")
    rep = D.report(df, list(registry.ALL), list(registry.CALIBRATION),
                   registry.price_order(registry.ALL))
    rep["inputs"] = {"outputs_csv": f"data/live/{out_dir.name}/outputs.csv",
                     "price_order": registry.price_order(registry.ALL)}
    return (json.dumps(rep, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def cmd_dp3(out: str = "s6_pilot") -> None:
    out_dir = LIVE_DIR / out
    b = dp3_bytes(out_dir)
    (out_dir / "dp3.json").write_bytes(b)
    rep = json.loads(b)
    print(rep["label"])
    p = rep["primary"]
    print(f"G = {p['G']} points, SD = {p['SD']}, 2 x SD = {p['threshold']}, best single {p['best_single']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m router.experiments.s6_pilot")
    ap.add_argument("cmd", choices=["score", "dp3"])
    ap.add_argument("--out", default="s6_pilot")
    a = ap.parse_args(argv)
    {"score": cmd_score, "dp3": cmd_dp3}[a.cmd](a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
