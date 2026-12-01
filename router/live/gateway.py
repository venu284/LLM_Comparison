"""The S6 live gateway (S6 spec §5.2, §8, §10): request bodies, the cache key, response parsing, the
spend ledger with its stop rule, and the three provider clients over raw HTTPS (`httpx`).

No secret is ever logged: the call log and the cache hold request bodies and response JSON only,
never headers. Keys are read from `pipeline/.env` by name and live only in the client headers.
Every client takes an `httpx` transport, so the tests run on stubs and make no live call.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from router.live import cache as C
from router.live.registry import PROMPT_TEMPLATE_VERSION, TEMPERATURE, Model
from router.settings import LIVE_BUDGET_USD, REPO_ROOT

API = {
    "groq": {"base": "https://api.groq.com", "api_version": "openai-v1",
             "endpoint": "chat.completions", "env": "GROQ_API_KEY"},
    "google": {"base": "https://generativelanguage.googleapis.com", "api_version": "v1beta",
               "endpoint": "generateContent", "env": "GEMINI_API_KEY"},
    "anthropic": {"base": "https://api.anthropic.com", "api_version": "2023-06-01",
                  "endpoint": "messages.batches", "env": "ANTHROPIC_API_KEY"},
}
ANTHROPIC_VERSION = API["anthropic"]["api_version"]
CALL_LOG = REPO_ROOT / "data" / "live" / "call_log.jsonl"
KEY_PATTERNS = (re.compile(r"gsk_[A-Za-z0-9]{20,}"), re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
                re.compile(r"AIza[0-9A-Za-z_-]{30,}"), re.compile(r"postgres(ql)?://\S+"))
RATELIMIT_PREFIX = "x-ratelimit-"
ORG_ID = re.compile(r"org_[A-Za-z0-9]{10,}")


def redact(text: str) -> str:
    """Account identifiers in provider error text are not logged."""
    return ORG_ID.sub("org_<redacted>", text)


class StopRule(Exception):
    """A paid request would cross the approved amount or the budget, or a bound check failed."""


class SizeRefused(Exception):
    """The provider refused the request as too large for its token limit."""


class OtpmRefused(SizeRefused):
    """Groq's free-plan refusal of a request whose expected output exceeds the output-tokens-per-
    minute limit (no retry-after; not a cap refusal: observed at checkpoint 3, spec §10.4 record)."""


class QuotaExhausted(Exception):
    """A 429 whose retry-after is beyond what a session waits (the daily quota)."""


class ProviderError(Exception):
    pass


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def env_file() -> Path:
    """`pipeline/.env` of the main checkout (a worktree has none of its own)."""
    for root in (REPO_ROOT, *REPO_ROOT.parents):
        p = root / "pipeline" / ".env"
        if p.exists():
            return p
    raise FileNotFoundError("pipeline/.env not found")


def load_keys(path: Path | None = None) -> dict[str, str]:
    from dotenv import dotenv_values
    vals = dotenv_values(path or env_file())
    return {prov: vals.get(a["env"]) or "" for prov, a in API.items()}


# ------------------------------------------------------------------------------ requests and keys
def messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


def ident(model: Model, prompt: str, task_id: str, run_index: int, cap: int) -> dict:
    a = API[model.provider]
    return {"provider": model.provider, "model_id": model.model_id, "api_version": a["api_version"],
            "endpoint": a["endpoint"], "messages": messages(prompt), "max_tokens": cap,
            "temperature": TEMPERATURE if model.temperature_supported else "omitted",
            "reasoning": model.reasoning, "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "task_id": task_id, "run_index": run_index}


def request_body(model: Model, prompt: str, cap: int) -> dict:
    temp = {"temperature": TEMPERATURE} if model.temperature_supported else {}
    if model.provider == "groq":
        return {"model": model.model_id, "messages": messages(prompt),
                "max_completion_tokens": cap, **temp, **model.reasoning}
    if model.provider == "google":
        gen = {"maxOutputTokens": cap, **temp, **model.reasoning}
        return {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
    if model.provider == "anthropic":
        return {"model": model.model_id, "max_tokens": cap, **temp, "messages": messages(prompt)}
    raise ValueError(model.provider)


def worst_case(model: Model, prompt: str, cap: int) -> float:
    """Spec §5.2: UTF-8 bytes of the prompt x input price + cap x output price, on the path used.
    Zero for an unpaid (free-plan) model."""
    if not model.paid:
        return 0.0
    pin, pout = model.price
    return (len(prompt.encode("utf-8")) * pin + cap * pout) / 1e6


# ------------------------------------------------------------------------------ responses
@dataclass(frozen=True)
class Parsed:
    text: str
    tokens_in: int
    tokens_out: int          # everything billed as output (thinking included)
    thoughts: int            # reasoning / thinking tokens where reported
    finish: str
    truncated: bool
    returned_model: str
    reasoning_present: bool


def parse(provider: str, body: dict) -> Parsed:
    if provider == "groq":
        ch = (body.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = body.get("usage") or {}
        content = msg.get("content") or ""
        rt = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
        finish = ch.get("finish_reason") or ""
        return Parsed(content, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                      int(rt), finish, finish == "length", body.get("model") or "",
                      bool(msg.get("reasoning")) or "<think>" in content or rt > 0)
    if provider == "google":
        cand = (body.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = body.get("usageMetadata") or {}
        th = int(u.get("thoughtsTokenCount") or 0)
        finish = cand.get("finishReason") or ""
        return Parsed(text, int(u.get("promptTokenCount") or 0),
                      int(u.get("candidatesTokenCount") or 0) + th, th, finish,
                      finish == "MAX_TOKENS", body.get("modelVersion") or "", th > 0)
    if provider == "anthropic":
        blocks = body.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        u = body.get("usage") or {}
        finish = body.get("stop_reason") or ""
        return Parsed(text, int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0), 0,
                      finish, finish == "max_tokens", body.get("model") or "",
                      any(b.get("type") == "thinking" for b in blocks))
    raise ValueError(provider)


def cost(model: Model, p: Parsed, notional: bool = False) -> float:
    """Actual cost on the path used; for a free-plan model 0 unless `notional`."""
    if not model.paid and not notional:
        return 0.0
    pin, pout = model.price
    return (p.tokens_in * pin + p.tokens_out * pout) / 1e6


def check_bounds(model: Model, prompt: str, cap: int, p: Parsed) -> list[str]:
    """Spec §10.5 per-call bound checks; a non-empty list stops paid calls."""
    bad = []
    if model.paid and cost(model, p) > worst_case(model, prompt, cap) + 1e-12:
        bad.append(f"cost {cost(model, p):.6f} above worst case {worst_case(model, prompt, cap):.6f}")
    if p.tokens_out > cap:
        bad.append(f"output tokens {p.tokens_out} above cap {cap}")
    return bad


# ------------------------------------------------------------------------------ ledger
class Ledger:
    """Append-only call log plus the stop rule (spec §5.2, §10.5). `spent` is the sum of logged paid
    costs; `pending` is the worst case of submitted batches not yet ended."""

    def __init__(self, path: Path = CALL_LOG, approved_usd: float = 0.0,
                 budget_usd: float = LIVE_BUDGET_USD):
        self.path = Path(path)
        self.approved_usd = approved_usd
        self.budget_usd = budget_usd

    def lines(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def spent(self) -> float:
        return sum(float(l.get("cost_usd") or 0) for l in self.lines() if l.get("paid"))

    def pending(self) -> float:
        L = self.lines()
        ended = {l["batch_id"] for l in L if l.get("kind") == "batch_end"}
        return sum(float(l["worst_usd"]) for l in L
                   if l.get("kind") == "batch_submit" and l["batch_id"] not in ended)

    def committed(self, extra: float = 0.0) -> float:
        return self.spent() + self.pending() + extra

    def check(self, extra: float) -> dict:
        spent, pending = self.spent(), self.pending()
        committed = spent + pending + extra
        state = {"spent_usd": round(spent, 6), "pending_usd": round(pending, 6),
                 "committed_usd": round(committed, 6), "approved_usd": self.approved_usd}
        if committed > self.approved_usd + 1e-12:
            raise StopRule(f"committed ${committed:.4f} would exceed the approved "
                           f"${self.approved_usd:.2f}")
        if committed > self.budget_usd + 1e-12:
            raise StopRule(f"committed ${committed:.4f} would exceed the budget ${self.budget_usd}")
        return state

    def append(self, rec: dict) -> dict:
        rec = {"utc": now_utc(), **rec}
        line = redact(json.dumps(rec, sort_keys=True, ensure_ascii=False))
        if any(p.search(line) for p in KEY_PATTERNS):
            raise ValueError("refusing to log a key-like string")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return rec


# ------------------------------------------------------------------------------ clients
def ratelimit_headers(h: httpx.Headers) -> dict:
    out = {k.lower(): v for k, v in h.items() if k.lower().startswith(RATELIMIT_PREFIX)}
    if "retry-after" in h:
        out["retry-after"] = h["retry-after"]
    return out


_DUR = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?$")


def parse_duration(s: str | None) -> float:
    """Groq reset values such as '7.66s', '2m59.56s', '1h2m3s', '350ms'. Unknown -> 0."""
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    m = _DUR.match(s.strip())
    if not m:
        return 0.0
    h, mi, se, ms = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mi * 60 + se + ms / 1000


def is_size_refusal(status: int, body: dict | str, headers: httpx.Headers) -> bool:
    text = json.dumps(body) if isinstance(body, dict) else str(body)
    if status == 413:
        return True
    return status in (400, 429) and "retry-after" not in headers and bool(
        re.search(r"too large|request_too_large|tokens per minute|TPM", text, re.I))


class Clients:
    """Thin raw-HTTPS clients. `transport` is an httpx transport (a MockTransport in tests)."""

    def __init__(self, keys: dict[str, str], transport: httpx.BaseTransport | None = None,
                 timeout: float = 300.0):
        self._keys = keys
        self._transport = transport
        self._timeout = timeout
        self._c: dict[str, httpx.Client] = {}

    def _headers(self, provider: str) -> dict:
        k = self._keys.get(provider) or ""
        if not k:
            raise ProviderError(f"no key for {provider} in pipeline/.env")
        if provider == "groq":
            return {"Authorization": f"Bearer {k}"}
        if provider == "google":
            return {"x-goog-api-key": k}
        return {"x-api-key": k, "anthropic-version": ANTHROPIC_VERSION}

    def client(self, provider: str) -> httpx.Client:
        if provider not in self._c:
            self._c[provider] = httpx.Client(base_url=API[provider]["base"],
                                             headers=self._headers(provider),
                                             transport=self._transport, timeout=self._timeout)
        return self._c[provider]

    # model listing (free) ---------------------------------------------------------------
    def model_listed(self, provider: str, model_id: str) -> tuple[bool, str]:
        c = self.client(provider)
        if provider == "groq":
            r = c.get("/openai/v1/models")
            ids = [m.get("id") for m in (r.json().get("data") or [])] if r.status_code == 200 else []
            return model_id in ids, f"HTTP {r.status_code}"
        if provider == "google":
            r = c.get(f"/v1beta/models/{model_id}")
        else:
            r = c.get(f"/v1/models/{model_id}")
        return r.status_code == 200, f"HTTP {r.status_code}"

    # synchronous generation -------------------------------------------------------------
    def generate(self, model: Model, body: dict) -> tuple[int, dict | str, httpx.Headers]:
        c = self.client(model.provider)
        if model.provider == "groq":
            r = c.post("/openai/v1/chat/completions", json=body)
        elif model.provider == "google":
            r = c.post(f"/v1beta/models/{model.model_id}:generateContent", json=body)
        else:
            raise ValueError("Opus goes through the batch API")
        try:
            data = r.json()
        except ValueError:
            data = r.text[:2000]
        return r.status_code, data, r.headers

    # Anthropic Message Batches ------------------------------------------------------------
    def batch_create(self, requests: list[dict]) -> dict:
        r = self.client("anthropic").post("/v1/messages/batches", json={"requests": requests})
        if r.status_code != 200:
            raise ProviderError(f"batch create HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def batch_get(self, batch_id: str) -> dict:
        r = self.client("anthropic").get(f"/v1/messages/batches/{batch_id}")
        if r.status_code != 200:
            raise ProviderError(f"batch get HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def batch_results(self, batch: dict) -> list[dict]:
        url = batch.get("results_url") or f"/v1/messages/batches/{batch['id']}/results"
        r = self.client("anthropic").get(url)
        if r.status_code != 200:
            raise ProviderError(f"batch results HTTP {r.status_code}: {r.text[:500]}")
        return [json.loads(l) for l in r.text.splitlines() if l.strip()]


# ------------------------------------------------------------------------------ synchronous call
def call_with_retries(clients: Clients, model: Model, body: dict, *, max_attempts: int = 5,
                      max_wait_s: float = 900.0, sleep=time.sleep, log=None):
    """One synchronous request with spec §8's retries: 429 waits `retry-after` (or backs off), 5xx
    backs off, up to `max_attempts`. Raises SizeRefused, QuotaExhausted or ProviderError. Returns
    (data, ratelimit headers, attempts). `log(attempt_record)` is called for every attempt."""
    for attempt in range(1, max_attempts + 1):
        try:
            status, data, headers = clients.generate(model, body)
        except httpx.HTTPError as e:
            status, data, headers = 0, f"{type(e).__name__}", httpx.Headers()
        rl = ratelimit_headers(headers)
        if log:
            log({"attempt": attempt, "status": status, "ratelimit": rl,
                 "error": None if status == 200 else (data if isinstance(data, str)
                                                      else json.dumps(data)[:500])})
        if status == 200:
            return data, rl, attempt
        if is_size_refusal(status, data, headers):
            msg = redact(json.dumps(data)[:500] if isinstance(data, dict) else str(data)[:500])
            raise (OtpmRefused if "OTPM" in msg else SizeRefused)(msg)
        if status == 429 or status >= 500 or status == 0:
            wait = parse_duration(headers.get("retry-after")) if "retry-after" in headers else 0.0
            if wait > max_wait_s:
                raise QuotaExhausted(f"retry-after {wait:.0f}s")
            sleep(max(wait, min(2.0 ** attempt, 60.0)))
            continue
        raise ProviderError(f"HTTP {status}: {json.dumps(data)[:500] if isinstance(data, dict) else data}")
    raise ProviderError(f"gave up after {max_attempts} attempts")
