"""S6 checkpoint 3 collection (S6 spec §6, §8, §10). Live calls happen only here.

    python -m router.experiments.s6_live draw           # pilot tasks, stream 51 (§10.3)
    python -m router.experiments.s6_live check-models   # every pool id listed by its provider
    python -m router.experiments.s6_live probe          # Groq probes: limits, cap C, Qwen effort (§10.4)
    python -m router.experiments.s6_live opus-submit    # the Opus batch (pilot x 2 runs), stop rule
    python -m router.experiments.s6_live opus-collect   # poll the batch, cache its results
    python -m router.experiments.s6_live gemini         # Gemini (pilot x 2 runs), stop rule
    python -m router.experiments.s6_live groq           # 3 Groq models: pilot first, then sealed
    python -m router.experiments.s6_live seal           # sealed-key manifest (§10.6)
    python -m router.experiments.s6_live status         # counts and spend

Nothing here prints response text. The approved amount for the pilot is $5.00 combined across
Anthropic and Gemini (§10.1); the ledger refuses any paid request that would cross it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from router.live import cache as C
from router.live import gateway as G
from router.live import registry
from router.settings import BENCHMARK_DIR, GATE_SEED, REPO_ROOT

LIVE_DIR = REPO_ROOT / "data" / "live"
PILOT_FILE = LIVE_DIR / "s6_pilot_tasks.json"
PROBE_FILE = LIVE_DIR / "s6_groq_probe.json"
SEAL_FILE = LIVE_DIR / "s6_sealed_manifest.json"
BATCH_DIR = LIVE_DIR / "s6_opus_batches"
APPROVED_USD = 5.00
PILOT_PER_CATEGORY = 4
RUNS = (1, 2)
GROQ_MIN_INTERVAL_S = 2.1        # 30 RPM (Developer-plan page figure; no header gives RPM)
GEMINI_MIN_INTERVAL_S = 12.0     # 5 RPM start (§10.5)
PROBE_TASK = "BF-009"            # longest prompt of the 65 (1,158 bytes)


def task_files() -> dict[str, Path]:
    return {p.stem: p for p in sorted((BENCHMARK_DIR / "tasks").glob("*/*.json"))}


def prompt_of(task_id: str) -> str:
    return json.loads(task_files()[task_id].read_text(encoding="utf-8"))["prompt"]


# ------------------------------------------------------------------------------------ draw
def draw_pilot(seed: int = GATE_SEED) -> dict:
    """Spec §6.1 (a): per category (sorted), sort the ids, permute with stream 51 keyed by the
    category's index, take the first 4."""
    from router.sim import stats
    by_cat: dict[str, list[str]] = {}
    for tid, p in task_files().items():
        by_cat.setdefault(json.loads(p.read_text(encoding="utf-8"))["category"], []).append(tid)
    out = {}
    for i, cat in enumerate(sorted(by_cat)):
        ids = sorted(by_cat[cat])
        perm = stats.rng(seed, "s6_pilot_tasks", i).permutation(len(ids))
        out[cat] = sorted(ids[j] for j in perm[:PILOT_PER_CATEGORY])
    tasks = sorted(t for v in out.values() for t in v)
    return {"rule": "S6 spec §6.1 (a): per category, sorted ids permuted by "
                    "stats.rng(seed, 's6_pilot_tasks', category_index), first 4",
            "seed": seed, "stream": {"name": "s6_pilot_tasks", "id": stats.STREAM_IDS["s6_pilot_tasks"]},
            "categories": sorted(by_cat), "by_category": out, "tasks": tasks}


def pilot_tasks() -> list[str]:
    return json.loads(PILOT_FILE.read_text(encoding="utf-8"))["tasks"]


def cmd_draw() -> None:
    if PILOT_FILE.exists():
        sys.exit(f"{PILOT_FILE} exists")
    d = draw_pilot()
    PILOT_FILE.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(d["by_category"], indent=1))


# ------------------------------------------------------------------------------------ settings
def settings() -> dict:
    if not PROBE_FILE.exists():
        sys.exit("run the probe first (spec §10.4)")
    return json.loads(PROBE_FILE.read_text(encoding="utf-8"))


def model(mid: str, st: dict | None = None) -> registry.Model:
    st = st if st is not None else settings()
    return registry.get(mid, qwen_effort=st.get("qwen_reasoning_effort"))


def cells(tasks: list[str]) -> list[tuple[str, int]]:
    return [(t, r) for r in RUNS for t in tasks]


def _clients() -> G.Clients:
    return G.Clients(G.load_keys())


def _say(*a) -> None:
    print(*a, flush=True)


# ------------------------------------------------------------------------------------ check
def cmd_check_models(clients: G.Clients | None = None, ledger: G.Ledger | None = None) -> bool:
    clients = clients or _clients()
    ledger = ledger or G.Ledger(approved_usd=APPROVED_USD)
    ok = True
    for m in registry.POOL:
        listed, how = clients.model_listed(m.provider, m.model_id)
        ledger.append({"kind": "model_check", "provider": m.provider, "model_id": m.model_id,
                       "listed": listed, "status": how, "paid": False})
        _say(f"{m.model_id:28s} {m.provider:9s} listed={listed} ({how})")
        ok &= listed
    if not ok:
        _say("STOP: a pool model id is not listed (the go-ahead's retirement stop)")
    return ok


# ------------------------------------------------------------------------------------ probe
def probe_one(clients: G.Clients, ledger: G.Ledger, mid: str, sleep=time.sleep) -> dict:
    """Spec §10.4. Steps the cap down on a size refusal; waits out one transient 429."""
    m = registry.get(mid)
    if mid == "qwen/qwen3.8-27b":
        m = registry.Model(**{**m.__dict__, "reasoning": {}})     # no reasoning_effort on the probe
    prompt = prompt_of(PROBE_TASK)
    tried = []
    for cap in registry.CAP_STEPS:
        body = G.request_body(m, prompt, cap)
        for attempt in (1, 2):
            status, data, headers = clients.generate(m, body)
            rl = G.ratelimit_headers(headers)
            refused = status != 200 and G.is_size_refusal(status, data, headers)
            p = G.parse("groq", data) if status == 200 else None
            rec = {"kind": "probe", "provider": "groq", "model_id": mid, "cap": cap,
                   "attempt": attempt, "status": status, "ratelimit": rl, "size_refused": refused,
                   "paid": False, "cost_usd": 0.0,
                   "error": None if status == 200 else (json.dumps(data)[:500] if isinstance(data, dict)
                                                        else str(data)[:500])}
            if p:
                rec.update(tokens_in=p.tokens_in, tokens_out=p.tokens_out, thoughts=p.thoughts,
                           finish=p.finish, returned_model=p.returned_model,
                           reasoning_present=p.reasoning_present,
                           think_tag_in_content="<think>" in p.text)
            ledger.append(rec)
            tried.append(rec)
            _say(f"probe {mid} cap={cap} attempt={attempt} HTTP {status} refused={refused}"
                 + (f" in={p.tokens_in} out={p.tokens_out} finish={p.finish} "
                    f"reasoning={p.reasoning_present}" if p else ""))
            if status == 429 and "retry-after" in headers and attempt == 1:
                sleep(min(G.parse_duration(headers["retry-after"]) + 1, 120))
                continue
            break
        if status == 200:
            return {"model_id": mid, "accepted_cap": cap, "attempts": tried}
        if not refused:
            return {"model_id": mid, "accepted_cap": None, "error": rec["error"], "attempts": tried}
    return {"model_id": mid, "accepted_cap": None, "refused_at_min": True, "attempts": tried}


def settle(results: list[dict]) -> dict:
    caps = [r.get("accepted_cap") for r in results]
    if any(c is None for c in caps):
        return {"cap": None, "stop": "a Groq model refused every cap down to 4,096 or failed"}
    cap = min(caps)
    q = next(r for r in results if r["model_id"] == "qwen/qwen3.8-27b")
    ok = [a for a in q["attempts"] if a["status"] == 200][-1]
    return {"cap": cap, "qwen_reasoning_effort": "default" if ok["reasoning_present"] else "none",
            "qwen_probe_reasoning_present": ok["reasoning_present"]}


def cmd_probe(clients: G.Clients | None = None, ledger: G.Ledger | None = None,
              sleep=time.sleep) -> dict:
    if PROBE_FILE.exists():
        sys.exit(f"{PROBE_FILE} exists")
    clients = clients or _clients()
    ledger = ledger or G.Ledger(approved_usd=APPROVED_USD)
    res = [probe_one(clients, ledger, mid, sleep) for mid in registry.GROQ]
    out = {"rule": "S6 spec §10.4", "probe_task": PROBE_TASK,
           "probe_prompt_bytes": len(prompt_of(PROBE_TASK).encode()),
           "header_meaning": {"x-ratelimit-limit-requests": "requests per day (Groq rate-limit page)",
                              "x-ratelimit-limit-tokens": "tokens per minute (Groq rate-limit page)",
                              "requests_per_minute": "not observable from the API",
                              "tokens_per_day": "not observable from the API"},
           "results": [{k: v for k, v in r.items()} for r in res], **settle(res)}
    PROBE_FILE.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _say(json.dumps({k: out[k] for k in ("cap", "qwen_reasoning_effort") if k in out}))
    if out.get("cap") is None:
        _say("STOP:", out.get("stop"))
    return out


# ------------------------------------------------------------------------------------ cache entries
def _meta(m: registry.Model, p: G.Parsed, task_id: str, run: int, pilot: set, **extra) -> dict:
    return {"provider": m.provider, "model_id": m.model_id, "returned_model": p.returned_model,
            "date_utc": G.now_utc(), "tokens_in": p.tokens_in, "tokens_out": p.tokens_out,
            "thoughts_tokens": p.thoughts, "cost_usd": round(G.cost(m, p), 8),
            "notional_cost_usd": round(G.cost(m, p, notional=True), 8), "finish": p.finish,
            "truncated_output": p.truncated, "temperature_sent": m.temperature_supported,
            "task_id": task_id, "run_index": run, "sealed": task_id not in pilot, **extra}


def sync_cell(clients, ledger, cache, m, task_id, run, cap, pilot, sleep=time.sleep) -> str:
    """One synchronous cell (Groq or Gemini). Returns a status word."""
    prompt = prompt_of(task_id)
    idn = G.ident(m, prompt, task_id, run, cap)
    key = C.cache_key(idn)
    if cache.has(key):
        return "cached"
    worst = G.worst_case(m, prompt, cap)
    state = ledger.check(worst) if m.paid else {}
    body = G.request_body(m, prompt, cap)
    base = {"kind": "call", "key": key, "provider": m.provider, "model_id": m.model_id,
            "task_id": task_id, "run_index": run, "paid": m.paid, "worst_usd": round(worst, 8),
            **state}

    def log_attempt(a):
        if a["status"] != 200:
            # A 5xx or transport failure may have been processed: log it at its worst case (§5.2).
            # A 429 or other 4xx is refused before generation and costs nothing.
            charged = worst if (m.paid and (a["status"] >= 500 or a["status"] == 0)) else 0.0
            ledger.append({**base, "kind": "call_failed", "cost_usd": round(charged, 8), **a})

    data, rl, attempts = G.call_with_retries(clients, m, body, sleep=sleep, log=log_attempt)
    p = G.parse(m.provider, data)
    meta = _meta(m, p, task_id, run, pilot, attempts=attempts)
    cache.put(key, {"key": key, "ident": idn, "request": body, "response": data, "meta": meta})
    bad = G.check_bounds(m, prompt, cap, p)
    ledger.append({**base, "status": 200, "returned_model": p.returned_model,
                   "tokens_in": p.tokens_in, "tokens_out": p.tokens_out, "thoughts": p.thoughts,
                   "cost_usd": meta["cost_usd"], "notional_cost_usd": meta["notional_cost_usd"],
                   "finish": p.finish, "truncated_output": p.truncated, "ratelimit": rl,
                   "attempts": attempts, "bound_violations": bad, "sealed": meta["sealed"]})
    _say(f"{m.model_id} {task_id} r{run} {key[:10]} in={p.tokens_in} out={p.tokens_out} "
         f"finish={p.finish}{' SEALED' if meta['sealed'] else ''}")
    if bad and m.paid:
        raise G.StopRule(f"bound check failed on {key}: {bad}")
    return "ok"


# ------------------------------------------------------------------------------------ Gemini
def cmd_gemini(clients=None, ledger=None, cache=None, sleep=time.sleep) -> None:
    st = settings()
    clients, ledger, cache = clients or _clients(), ledger or G.Ledger(approved_usd=APPROVED_USD), cache or C.Cache()
    m = model("gemini-3.1-flash-lite", st)
    pilot = set(pilot_tasks())
    last = 0.0
    for t, r in cells(pilot_tasks()):
        wait = last + GEMINI_MIN_INTERVAL_S - time.monotonic()
        if wait > 0 and not cache.has(C.cache_key(G.ident(m, prompt_of(t), t, r, st["cap"]))):
            sleep(wait)
        s = sync_cell(clients, ledger, cache, m, t, r, st["cap"], pilot, sleep)
        if s == "ok":
            last = time.monotonic()
    _say(f"gemini done; spent ${ledger.spent():.4f}, pending ${ledger.pending():.4f}")


# ------------------------------------------------------------------------------------ Opus batch
def cmd_opus_submit(clients=None, ledger=None, cache=None) -> str | None:
    st = settings()
    clients, ledger, cache = clients or _clients(), ledger or G.Ledger(approved_usd=APPROVED_USD), cache or C.Cache()
    m = model("claude-opus-4-6", st)
    cap = st["cap"]
    pending_keys = set()
    for f in sorted(BATCH_DIR.glob("*.json")) if BATCH_DIR.exists() else []:
        b = json.loads(f.read_text(encoding="utf-8"))
        if not b.get("ended"):
            pending_keys |= set(b["items"])
    reqs, items, worst = [], {}, 0.0
    for t, r in cells(pilot_tasks()):
        prompt = prompt_of(t)
        idn = G.ident(m, prompt, t, r, cap)
        key = C.cache_key(idn)
        if cache.has(key) or key in pending_keys:
            continue
        body = G.request_body(m, prompt, cap)
        reqs.append({"custom_id": key, "params": body})
        items[key] = {"ident": idn, "request": body, "worst_usd": G.worst_case(m, prompt, cap)}
        worst += items[key]["worst_usd"]
    if not reqs:
        _say("nothing to submit")
        return None
    state = ledger.check(worst)
    batch = clients.batch_create(reqs)
    bid = batch["id"]
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    (BATCH_DIR / f"{bid}.json").write_text(json.dumps(
        {"batch_id": bid, "anthropic_version": G.ANTHROPIC_VERSION, "items": items, "ended": False},
        indent=1, sort_keys=True) + "\n", encoding="utf-8")
    ledger.append({"kind": "batch_submit", "provider": "anthropic", "model_id": m.model_id,
                   "batch_id": bid, "n_requests": len(reqs), "worst_usd": round(worst, 8),
                   "paid": True, "cost_usd": 0.0, **state})
    _say(f"submitted batch {bid}: {len(reqs)} requests, worst case ${worst:.4f}, {state}")
    return bid


def cmd_opus_collect(clients=None, ledger=None, cache=None, poll_s: float = 60.0,
                     sleep=time.sleep, max_polls: int = 24 * 60) -> None:
    clients, ledger, cache = clients or _clients(), ledger or G.Ledger(approved_usd=APPROVED_USD), cache or C.Cache()
    st = settings()
    m = model("claude-opus-4-6", st)
    pilot = set(pilot_tasks())
    for f in sorted(BATCH_DIR.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("ended"):
            continue
        bid = rec["batch_id"]
        for _ in range(max_polls):
            b = clients.batch_get(bid)
            if b.get("processing_status") == "ended":
                break
            _say(f"batch {bid}: {b.get('processing_status')} {b.get('request_counts')}")
            sleep(poll_s)
        else:
            _say(f"batch {bid} not ended after {max_polls} polls")
            continue
        bad_all = []
        for line in clients.batch_results(b):
            key = line["custom_id"]
            item = rec["items"][key]
            res = line.get("result") or {}
            if res.get("type") != "succeeded":
                ledger.append({"kind": "batch_item_failed", "provider": "anthropic",
                               "model_id": m.model_id, "batch_id": bid, "key": key,
                               "result_type": res.get("type"), "paid": True, "cost_usd": 0.0,
                               "error": json.dumps(res.get("error"))[:500]})
                _say(f"opus {key[:10]} {res.get('type')}")
                continue
            msg = res["message"]
            p = G.parse("anthropic", msg)
            t, r = item["ident"]["task_id"], item["ident"]["run_index"]
            prompt = item["ident"]["messages"][0]["content"]
            meta = _meta(m, p, t, r, pilot, batch_id=bid)
            if not cache.has(key):
                cache.put(key, {"key": key, "ident": item["ident"], "request": item["request"],
                                "response": msg, "meta": meta})
            bad = G.check_bounds(m, prompt, item["ident"]["max_tokens"], p)
            bad_all += bad
            ledger.append({"kind": "batch_item", "provider": "anthropic", "model_id": m.model_id,
                           "batch_id": bid, "key": key, "task_id": t, "run_index": r,
                           "returned_model": p.returned_model, "tokens_in": p.tokens_in,
                           "tokens_out": p.tokens_out, "cost_usd": meta["cost_usd"],
                           "worst_usd": round(item["worst_usd"], 8), "finish": p.finish,
                           "truncated_output": p.truncated, "paid": True, "bound_violations": bad})
            _say(f"opus {t} r{r} {key[:10]} in={p.tokens_in} out={p.tokens_out} finish={p.finish}")
        ledger.append({"kind": "batch_end", "provider": "anthropic", "batch_id": bid, "paid": True,
                       "cost_usd": 0.0, "request_counts": b.get("request_counts")})
        rec["ended"] = True
        f.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        _say(f"batch {bid} collected; spent ${ledger.spent():.4f}")
        if bad_all:
            raise G.StopRule(f"bound check failed in batch {bid}: {bad_all}")


# ------------------------------------------------------------------------------------ Groq
def groq_queue(tasks_all: list[str], pilot: list[str]) -> list[tuple[str, int]]:
    """Spec §10.6: the 20 pilot tasks x 2 runs first, then the 45 sealed tasks x 2 runs."""
    sealed = [t for t in tasks_all if t not in set(pilot)]
    return cells(pilot) + cells(sealed)


OTPM_WAIT_S = 65.0
OTPM_MAX_TRIES = 3


def cmd_groq(clients=None, ledger=None, cache=None, sleep=time.sleep, pilot_only=False,
             clock=time.monotonic, models=None) -> dict:
    st = settings()
    clients, ledger, cache = clients or _clients(), ledger or G.Ledger(approved_usd=APPROVED_USD), cache or C.Cache()
    pilot = pilot_tasks()
    q_all = groq_queue(sorted(task_files()), pilot)
    if pilot_only:
        q_all = cells(pilot)
    state = {}
    tries: dict = {}
    for mid in (models or registry.GROQ):
        m = model(mid, st)
        q = [c for c in q_all if not cache.has(C.cache_key(G.ident(m, prompt_of(c[0]), c[0], c[1], st["cap"])))]
        state[mid] = {"m": m, "q": q, "not_before": 0.0, "stopped": None, "served": 0}
    while True:
        live = [s for s in state.values() if s["q"] and not s["stopped"]]
        if not live:
            break
        s = min(live, key=lambda s: (s["not_before"], s["served"]))
        wait = s["not_before"] - clock()
        if wait > 0:
            sleep(wait)
        t, r = s["q"].pop(0)
        try:
            sync_cell(clients, ledger, cache, s["m"], t, r, st["cap"], set(pilot), sleep)
        except G.QuotaExhausted as e:
            s["stopped"] = f"quota: {e}"
            s["q"].insert(0, (t, r))
            ledger.append({"kind": "collection_stop", "provider": "groq", "model_id": s["m"].model_id,
                           "reason": s["stopped"], "paid": False, "cost_usd": 0.0})
            _say(f"{s['m'].model_id}: stopped ({s['stopped']}); {len(s['q'])} cells left")
            continue
        except G.OtpmRefused as e:
            n = tries[(s["m"].model_id, t, r)] = tries.get((s["m"].model_id, t, r), 0) + 1
            if n < OTPM_MAX_TRIES:
                s["q"].insert(0, (t, r))
                s["not_before"] = clock() + OTPM_WAIT_S
                _say(f"{s['m'].model_id} {t} r{r}: OTPM refusal {n}, waiting {OTPM_WAIT_S:.0f}s")
            else:
                ledger.append({"kind": "cell_missing", "provider": "groq", "model_id": s["m"].model_id,
                               "task_id": t, "run_index": r, "reason": f"OTPM refusal x{n}: {str(e)[:300]}",
                               "paid": False, "cost_usd": 0.0})
                _say(f"{s['m'].model_id} {t} r{r}: missing after {n} OTPM refusals")
            continue
        except (G.ProviderError, G.SizeRefused) as e:
            s["stopped"] = f"{type(e).__name__}: {str(e)[:200]}"
            s["q"].insert(0, (t, r))
            ledger.append({"kind": "collection_stop", "provider": "groq", "model_id": s["m"].model_id,
                           "reason": s["stopped"], "paid": False, "cost_usd": 0.0})
            _say(f"{s['m'].model_id}: stopped ({s['stopped']})")
            continue
        s["served"] += 1
        nb = clock() + GROQ_MIN_INTERVAL_S
        last = [l for l in ledger.lines()[-5:] if l.get("model_id") == s["m"].model_id
                and l.get("kind") == "call" and l.get("status") == 200]
        if last:
            rl = last[-1].get("ratelimit") or {}
            # The probe showed Groq checks TPM on tokens used, not on the cap (spec §10.4 record).
            need = last[-1].get("tokens_in", 400) + last[-1].get("tokens_out", 0)
            rem_t = rl.get("x-ratelimit-remaining-tokens")
            if rem_t is not None and float(rem_t) < need:
                nb = max(nb, clock() + G.parse_duration(rl.get("x-ratelimit-reset-tokens")) + 0.5)
            rem_r = rl.get("x-ratelimit-remaining-requests")
            if rem_r is not None and float(rem_r) < 1:
                s["stopped"] = "requests per day exhausted"
        s["not_before"] = nb
    summary = {mid: {"left": len(s["q"]), "stopped": s["stopped"]} for mid, s in state.items()}
    _say(json.dumps(summary))
    return summary


# ------------------------------------------------------------------------------------ seal, status
def seal_manifest(cache: C.Cache | None = None) -> dict:
    cache = cache or C.Cache()
    pilot = set(pilot_tasks())
    rows = []
    for e in cache.entries():
        if e["ident"]["task_id"] not in pilot:
            rows.append({"key": e["key"], "model_id": e["ident"]["model_id"],
                         "task_id": e["ident"]["task_id"], "run_index": e["ident"]["run_index"],
                         "sha256": cache.sha256(e["key"])})
    rows.sort(key=lambda r: (r["model_id"], r["task_id"], r["run_index"]))
    return {"rule": "S6 spec §10.6 (P8): sealed until S7.2; not executed, scored or read by any "
                    "analysis", "n": len(rows), "entries": rows}


def cmd_seal() -> None:
    d = seal_manifest()
    SEAL_FILE.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _say(f"sealed entries: {d['n']}")


def cmd_status() -> None:
    cache, ledger = C.Cache(), G.Ledger(approved_usd=APPROVED_USD)
    pilot = set(pilot_tasks()) if PILOT_FILE.exists() else set()
    counts: dict = {}
    for e in cache.entries():
        k = (e["ident"]["model_id"], "pilot" if e["ident"]["task_id"] in pilot else "sealed")
        counts[k] = counts.get(k, 0) + 1
    for k in sorted(counts):
        _say(f"{k[0]:28s} {k[1]:7s} {counts[k]}")
    _say(f"spent ${ledger.spent():.4f}  pending ${ledger.pending():.4f}  approved ${APPROVED_USD:.2f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m router.experiments.s6_live")
    p.add_argument("cmd", choices=["draw", "check-models", "probe", "opus-submit", "opus-collect",
                                   "gemini", "groq", "seal", "status"])
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--models", nargs="*")
    a = p.parse_args(argv)
    if a.cmd == "groq":
        cmd_groq(pilot_only=a.pilot_only, models=a.models)
    elif a.cmd == "check-models":
        return 0 if cmd_check_models() else 3
    else:
        {"draw": cmd_draw, "probe": cmd_probe, "opus-submit": cmd_opus_submit,
         "opus-collect": cmd_opus_collect, "gemini": cmd_gemini, "seal": cmd_seal,
         "status": cmd_status}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
