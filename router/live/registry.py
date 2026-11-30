"""The S6 live pool (S6 spec §4.3, §10.1-§10.2; CLAIMS S0.9 as amended by A10).

One entry per model: id, provider, family, sibling, role, the reasoning settings sent, and whether
`temperature` is sent. Prices come from `router.data.prices` (the single price source, R7).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from router.data import prices

TEMPERATURE = 0.2
PROMPT_TEMPLATE_VERSION = "phase5-user-prompt-v1"   # the task file's prompt as one user message
CAP_DEFAULT = 8192
CAP_STEPS = (8192, 7168, 6144, 5120, 4096)          # spec §10.4
CAP_MIN = 4096


@dataclass(frozen=True)
class Model:
    model_id: str
    provider: str            # "groq" | "google" | "anthropic"
    family: str
    role: str                # "calibration" | "held_out" | "paid_top"
    sibling_of: str | None = None
    reasoning: dict = field(default_factory=dict)   # provider fields sent as-is
    temperature_supported: bool = True
    batch: bool = False
    paid: bool = False

    @property
    def price(self) -> tuple[float, float]:
        return prices.live_price(self.model_id, batch=self.batch)

    @property
    def published_price(self) -> tuple[float, float]:
        return prices.live_price(self.model_id, batch=False)


POOL: tuple[Model, ...] = (
    Model("openai/gpt-oss-20b", "groq", "gpt-oss", "held_out", sibling_of="openai/gpt-oss-120b",
          reasoning={"reasoning_effort": "medium"}),
    Model("openai/gpt-oss-120b", "groq", "gpt-oss", "calibration",
          reasoning={"reasoning_effort": "medium"}),
    # reasoning_effort is pinned from the probe (spec §10.4); `with_qwen_effort` sets it.
    Model("qwen/qwen3.8-27b", "groq", "qwen", "calibration"),
    Model("gemini-3.1-flash-lite", "google", "gemini", "held_out",
          reasoning={"thinkingConfig": {"thinkingLevel": "minimal"}}, paid=True),
    Model("claude-opus-4-6", "anthropic", "claude", "paid_top", batch=True, paid=True),
)
BY_ID = {m.model_id: m for m in POOL}
GROQ = tuple(m.model_id for m in POOL if m.provider == "groq")
PAID = tuple(m.model_id for m in POOL if m.paid)
CALIBRATION = tuple(m.model_id for m in POOL if m.role in ("calibration", "paid_top"))
ALL = tuple(m.model_id for m in POOL)


def get(model_id: str, qwen_effort: str | None = None) -> Model:
    m = BY_ID[model_id]
    if model_id == "qwen/qwen3.8-27b" and qwen_effort is not None:
        if qwen_effort not in ("none", "default", "low", "medium", "high"):
            raise ValueError(qwen_effort)
        return Model(**{**m.__dict__, "reasoning": {"reasoning_effort": qwen_effort}})
    return m


def price_order(models=ALL) -> list[str]:
    return prices.live_price_order(models)
