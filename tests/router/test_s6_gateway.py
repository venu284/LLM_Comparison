"""S6.4 on stubbed providers (S6 spec §5.2, §8, §10). No live call: every request goes to an
httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from router.experiments import s6_live as L
from router.experiments import s6_pilot as P
from router.live import cache as C
from router.live import gateway as G
from router.live import registry
from router.settings import REPO_ROOT

FAKE = {"groq": "gsk_" + "x" * 8, "google": "g-test", "anthropic": "a-test"}   # not key-shaped
ST = {"cap": 8192, "qwen_reasoning_effort": "default"}


def _groq_ok(content="const a = 1;", finish="stop", out=50, model="openai/gpt-oss-120b", rl=None):
    h = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "999",
         "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "7000",
         "x-ratelimit-reset-tokens": "7.5s", **(rl or {})}
    body = {"model": model, "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 200, "completion_tokens": out}}
    return httpx.Response(200, json=body, headers=h)


def _gemini_ok(cand=40, thoughts=10, finish="STOP"):
    return httpx.Response(200, json={
        "candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": "code"}]},
                        "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 250, "candidatesTokenCount": cand,
                          "thoughtsTokenCount": thoughts}, "modelVersion": "gemini-3.1-flash-lite"})


class Stub:
    def __init__(self, handler):
        self.requests = []
        self.handler = handler

    def __call__(self, request):
        self.requests.append(request)
        return self.handler(request)


def clients(handler):
    s = Stub(handler)
    return G.Clients(FAKE, transport=httpx.MockTransport(s)), s


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "settings", lambda: dict(ST))
    monkeypatch.setattr(L, "pilot_tasks", lambda: ["API-001", "CSS-001"])
    monkeypatch.setattr(L, "BATCH_DIR", tmp_path / "batches")
    return {"ledger": G.Ledger(tmp_path / "log.jsonl", approved_usd=5.0),
            "cache": C.Cache(tmp_path / "cache"), "tmp": tmp_path}


# ------------------------------------------------------------------------------------ cache
def test_cache_key_includes_run_index_and_requires_every_field():
    m = registry.get("openai/gpt-oss-120b")
    a = G.ident(m, "p", "API-001", 1, 8192)
    b = G.ident(m, "p", "API-001", 2, 8192)
    assert C.cache_key(a) != C.cache_key(b)
    assert C.cache_key(a) == C.cache_key(dict(reversed(list(a.items()))))
    with pytest.raises(ValueError):
        C.cache_key({k: v for k, v in a.items() if k != "run_index"})


def test_cache_entries_are_written_once(tmp_path):
    c = C.Cache(tmp_path)
    idn = G.ident(registry.get("openai/gpt-oss-20b"), "p", "API-001", 1, 8192)
    k = C.cache_key(idn)
    c.put(k, {"key": k, "ident": idn, "response": {}})
    with pytest.raises(FileExistsError):
        c.put(k, {"key": k, "ident": idn, "response": {}})
    with pytest.raises(ValueError):
        C.Cache(tmp_path / "b").put("0" * 64, {"key": "0" * 64, "ident": idn})


# ------------------------------------------------------------------------------------ requests
def test_request_bodies_follow_the_ruled_settings():
    g = G.request_body(registry.get("openai/gpt-oss-120b"), "p", 8192)
    assert g["max_completion_tokens"] == 8192 and "max_tokens" not in g
    assert g["temperature"] == 0.2 and g["reasoning_effort"] == "medium"
    q = G.request_body(registry.get("qwen/qwen3.8-27b", qwen_effort="none"), "p", 4096)
    assert q["reasoning_effort"] == "none" and q["max_completion_tokens"] == 4096
    gm = G.request_body(registry.get("gemini-3.1-flash-lite"), "p", 8192)
    assert gm["generationConfig"] == {"maxOutputTokens": 8192, "temperature": 0.2,
                                      "thinkingConfig": {"thinkingLevel": "minimal"}}
    o = G.request_body(registry.get("claude-opus-4-6"), "p", 8192)
    assert o == {"model": "claude-opus-4-6", "max_tokens": 8192, "temperature": 0.2,
                 "messages": [{"role": "user", "content": "p"}]}
    assert "thinking" not in o


def test_worst_case_uses_bytes_and_the_batch_price():
    m = registry.get("claude-opus-4-6")
    prompt = L.prompt_of("BF-009")
    assert len(prompt.encode()) == 1158
    assert G.worst_case(m, prompt, 8192) == pytest.approx((1158 * 2.5 + 8192 * 12.5) / 1e6)
    assert G.worst_case(registry.get("openai/gpt-oss-120b"), prompt, 8192) == 0.0
    gm = registry.get("gemini-3.1-flash-lite")
    assert G.worst_case(gm, prompt, 8192) == pytest.approx((1158 * 0.25 + 8192 * 1.5) / 1e6)


def test_pilot_bound_fits_the_approved_amount():
    """Spec §10.5: 40 Opus batch + 40 Gemini calls at the longest prompt stay under $5.00."""
    p = L.prompt_of("BF-009")
    w = 40 * (G.worst_case(registry.get("claude-opus-4-6"), p, 8192)
              + G.worst_case(registry.get("gemini-3.1-flash-lite"), p, 8192))
    assert w < 5.0


def test_parse_maps_truncation_for_every_provider():
    assert G.parse("groq", _groq_ok(finish="length").json()).truncated
    assert G.parse("google", _gemini_ok(finish="MAX_TOKENS").json()).truncated
    p = G.parse("google", _gemini_ok().json())
    assert p.text == "code" and p.tokens_out == 50 and p.thoughts == 10
    a = G.parse("anthropic", {"content": [{"type": "text", "text": "x"}], "stop_reason": "max_tokens",
                              "usage": {"input_tokens": 3, "output_tokens": 4}, "model": "m"})
    assert a.truncated and a.tokens_out == 4
    q = G.parse("groq", _groq_ok(content="<think>hm</think>code").json())
    assert q.reasoning_present


# ------------------------------------------------------------------------------------ Anthropic path
def test_batch_create_sends_the_pinned_version_and_temperature():
    seen = {}

    def h(req):
        seen["url"] = str(req.url)
        seen["version"] = req.headers.get("anthropic-version")
        seen["has_key"] = bool(req.headers.get("x-api-key"))
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"id": "msgbatch_1", "processing_status": "in_progress"})

    c, _ = clients(h)
    m = registry.get("claude-opus-4-6")
    c.batch_create([{"custom_id": "k" * 64, "params": G.request_body(m, "p", 8192)}])
    assert seen["url"] == "https://api.anthropic.com/v1/messages/batches"
    assert seen["version"] == "2023-06-01" and seen["has_key"]
    assert seen["body"]["requests"][0]["params"]["temperature"] == 0.2


def test_opus_submit_refuses_a_batch_over_the_amount(env, monkeypatch):
    c, s = clients(lambda r: httpx.Response(200, json={"id": "msgbatch_1"}))
    env["ledger"].approved_usd = 0.10
    with pytest.raises(G.StopRule):
        L.cmd_opus_submit(c, env["ledger"], env["cache"])
    assert s.requests == []


def test_opus_batch_round_trip_caches_and_frees_pending(env):
    def h(req):
        path = req.url.path
        if req.method == "POST":
            return httpx.Response(200, json={"id": "msgbatch_1", "processing_status": "in_progress"})
        if path.endswith("/results"):
            reqs = h.reqs
            lines = [json.dumps({"custom_id": r["custom_id"], "result": {"type": "succeeded", "message": {
                "model": "claude-opus-4-6", "content": [{"type": "text", "text": "code"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 200, "output_tokens": 100}}}})
                for r in reqs]
            return httpx.Response(200, text="\n".join(lines))
        return httpx.Response(200, json={"id": "msgbatch_1", "processing_status": "ended",
                                         "request_counts": {"succeeded": 4}})

    def wrap(req):
        if req.method == "POST":
            h.reqs = json.loads(req.content)["requests"]
        return h(req)

    c, s = clients(wrap)
    bid = L.cmd_opus_submit(c, env["ledger"], env["cache"])
    assert bid == "msgbatch_1" and len(h.reqs) == 4
    assert env["ledger"].pending() > 0
    with pytest.raises(G.StopRule):                    # pending worst case is committed
        env["ledger"].check(5.0)
    L.cmd_opus_collect(c, env["ledger"], env["cache"], sleep=lambda s: None)
    assert env["ledger"].pending() == 0
    assert env["ledger"].spent() == pytest.approx(4 * (200 * 2.5 + 100 * 12.5) / 1e6)
    assert len(list(env["cache"].entries())) == 4
    assert L.cmd_opus_submit(c, env["ledger"], env["cache"]) is None      # all cached


# ------------------------------------------------------------------------------------ sync calls
def test_gemini_call_is_cached_logged_and_not_repeated(env):
    c, s = clients(lambda r: _gemini_ok())
    L.cmd_gemini(c, env["ledger"], env["cache"], sleep=lambda s: None)
    assert len(s.requests) == 4
    assert s.requests[0].headers.get("x-goog-api-key") == "g-test"
    assert str(s.requests[0].url).endswith("/v1beta/models/gemini-3.1-flash-lite:generateContent")
    L.cmd_gemini(c, env["ledger"], env["cache"], sleep=lambda s: None)
    assert len(s.requests) == 4                       # cache hits on the rerun
    calls = [l for l in env["ledger"].lines() if l["kind"] == "call"]
    assert len(calls) == 4 and all(l["paid"] for l in calls)
    assert env["ledger"].spent() == pytest.approx(4 * (250 * 0.25 + 50 * 1.5) / 1e6)


def test_gemini_bound_violation_stops(env):
    c, _ = clients(lambda r: _gemini_ok(cand=8192, thoughts=10))
    with pytest.raises(G.StopRule):
        L.cmd_gemini(c, env["ledger"], env["cache"], sleep=lambda s: None)


def test_paid_call_over_the_amount_is_not_sent(env):
    c, s = clients(lambda r: _gemini_ok())
    env["ledger"].approved_usd = 0.001
    with pytest.raises(G.StopRule):
        L.cmd_gemini(c, env["ledger"], env["cache"], sleep=lambda s: None)
    assert s.requests == []


def test_retries_and_quota_stop():
    seq = iter([httpx.Response(500, json={}), _groq_ok()])
    c, s = clients(lambda r: next(seq))
    data, rl, n = G.call_with_retries(c, registry.get("openai/gpt-oss-20b"), {}, sleep=lambda s: None)
    assert n == 2 and rl["x-ratelimit-limit-tokens"] == "8000"
    c, _ = clients(lambda r: httpx.Response(429, json={"error": {}}, headers={"retry-after": "3600"}))
    with pytest.raises(G.QuotaExhausted):
        G.call_with_retries(c, registry.get("openai/gpt-oss-20b"), {}, sleep=lambda s: None)
    c, _ = clients(lambda r: httpx.Response(413, json={"error": {"message": "Request too large"}}))
    with pytest.raises(G.SizeRefused):
        G.call_with_retries(c, registry.get("openai/gpt-oss-20b"), {}, sleep=lambda s: None)


def test_parse_duration():
    assert G.parse_duration("7.66s") == pytest.approx(7.66)
    assert G.parse_duration("2m59.56s") == pytest.approx(179.56)
    assert G.parse_duration("350ms") == pytest.approx(0.35)
    assert G.parse_duration("1h2m3s") == pytest.approx(3723)
    assert G.parse_duration("12") == 12


# ------------------------------------------------------------------------------------ probe
def test_probe_steps_the_cap_down_on_a_size_refusal(env):
    def h(req):
        b = json.loads(req.content)
        if b["model"] == "qwen/qwen3.8-27b" and b["max_completion_tokens"] > 7168:
            return httpx.Response(413, json={"error": {"message": "Request too large for model"}})
        assert "reasoning_effort" not in b or b["model"] != "qwen/qwen3.8-27b"
        return _groq_ok(content="<think>x</think>y" if "qwen" in b["model"] else "y", model=b["model"])

    c, _ = clients(h)
    res = [L.probe_one(c, env["ledger"], mid, sleep=lambda s: None) for mid in registry.GROQ]
    st = L.settle(res)
    assert st["cap"] == 7168 and st["qwen_reasoning_effort"] == "default"


def test_probe_refusal_at_4096_stops(env):
    c, _ = clients(lambda r: httpx.Response(413, json={"error": {"message": "too large"}}))
    res = [L.probe_one(c, env["ledger"], "openai/gpt-oss-20b", sleep=lambda s: None)]
    assert res[0]["accepted_cap"] is None and L.settle(res)["cap"] is None


def test_probe_waits_out_one_transient_429(env):
    seq = iter([httpx.Response(429, json={"error": {}}, headers={"retry-after": "2"}), _groq_ok()])
    c, _ = clients(lambda r: next(seq))
    r = L.probe_one(c, env["ledger"], "openai/gpt-oss-20b", sleep=lambda s: None)
    assert r["accepted_cap"] == 8192


# ------------------------------------------------------------------------------------ Groq and seal
def test_groq_queue_puts_the_pilot_first():
    q = L.groq_queue(["A", "B", "C", "D"], ["B", "D"])
    assert q[:4] == [("B", 1), ("D", 1), ("B", 2), ("D", 2)]
    assert set(q[4:]) == {("A", 1), ("C", 1), ("A", 2), ("C", 2)}


def test_groq_collection_pilot_first_and_quota_stop(env, monkeypatch):
    monkeypatch.setattr(L, "task_files", lambda: {t: None for t in ["API-001", "API-002", "CSS-001"]})
    monkeypatch.setattr(L, "prompt_of", lambda t: f"prompt {t}")
    n = {"x": 0}

    def h(req):
        n["x"] += 1
        if n["x"] > 9:
            return httpx.Response(429, json={"error": {}}, headers={"retry-after": "86400"})
        return _groq_ok(model=json.loads(req.content)["model"])

    c, s = clients(h)
    out = L.cmd_groq(c, env["ledger"], env["cache"], sleep=lambda s: None, clock=lambda: 0.0)
    cached = list(env["cache"].entries())
    assert len(cached) == 9
    assert all(not e["meta"]["sealed"] for e in cached)    # 3 per model, all pilot cells
    by_model = {}
    for e in cached:
        by_model.setdefault(e["meta"]["model_id"], []).append(e)
    assert sorted(len(v) for v in by_model.values()) == [3, 3, 3]
    assert all(v["stopped"].startswith("quota") for v in out.values())


def test_pilot_reader_refuses_sealed_tasks():
    with pytest.raises(P.SealViolation):
        P.pilot_cells(["API-001"], ST, tasks=["API-001", "API-002"])
    cells = P.pilot_cells(["API-001"], ST)
    assert {t for _, t, _, _ in cells} == {"API-001"} and len(cells) == 5 * 2


def test_log_refuses_key_like_strings(tmp_path):
    led = G.Ledger(tmp_path / "l.jsonl")
    with pytest.raises(ValueError):
        led.append({"x": "gsk_" + "A" * 40})


def test_no_key_pattern_in_stored_live_files():
    live = REPO_ROOT / "data" / "live"
    files = [live / "call_log.jsonl"] if (live / "call_log.jsonl").exists() else []
    files += sorted((live / "cache").glob("*/*.json")) if (live / "cache").exists() else []
    files += sorted(live.glob("s6_*.json"))
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert not any(p.search(text) for p in G.KEY_PATTERNS), f


def test_pilot_draw_is_four_per_category_and_matches_the_committed_file():
    from router.sim import stats
    assert stats.STREAM_IDS["s6_pilot_tasks"] == 51
    d = L.draw_pilot()
    assert len(d["tasks"]) == 20 and all(len(v) == 4 for v in d["by_category"].values())
    assert d == L.draw_pilot()
    if L.PILOT_FILE.exists():
        assert json.loads(L.PILOT_FILE.read_text(encoding="utf-8")) == d


def test_org_ids_are_redacted_in_the_log(tmp_path):
    led = G.Ledger(tmp_path / "l.jsonl")
    led.append({"error": "Request too large in organization `org_01abcdefghijklmnop` on OTPM"})
    text = (tmp_path / "l.jsonl").read_text()
    assert "org_01abcdefghij" not in text and "org_<redacted>" in text


def test_otpm_refusal_is_retried_then_marked_missing(env, monkeypatch):
    monkeypatch.setattr(L, "task_files", lambda: {t: None for t in ["API-001", "CSS-001"]})
    monkeypatch.setattr(L, "prompt_of", lambda t: f"prompt {t}")
    otpm = {"error": {"message": "Request too large for model on output tokens per minute (OTPM): "
                                 "Limit 1000, Requested 1225"}}
    c, s = clients(lambda r: httpx.Response(429, json=otpm))
    out = L.cmd_groq(c, env["ledger"], env["cache"], sleep=lambda s: None, clock=lambda: 0.0,
                     models=["qwen/qwen3.8-27b"], pilot_only=True)
    assert out["qwen/qwen3.8-27b"]["stopped"] is None and out["qwen/qwen3.8-27b"]["left"] == 0
    missing = [l for l in env["ledger"].lines() if l["kind"] == "cell_missing"]
    assert len(missing) == 4 and len(s.requests) == 4 * L.OTPM_MAX_TRIES


def test_no_org_id_in_stored_live_files():
    live = REPO_ROOT / "data" / "live"
    files = sorted((live / "cache").glob("*/*.json")) if (live / "cache").exists() else []
    files += sorted(live.glob("s6_*.json"))
    for f in files:
        assert not G.ORG_ID.search(f.read_text(encoding="utf-8")), f
