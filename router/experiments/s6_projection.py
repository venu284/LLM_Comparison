"""S6 spec §5: the paid-spend projection for the pilot and S7.2, from measured Phase 5 token counts.

    python -m router.experiments.s6_projection     # writes data/live/s6_spend_projection/

Every number is a **projection**, not a measurement of the paid model. The measured inputs are the
Phase 5 prompt and output token counts (`data/phase5_results.csv`, 324 rows with a response; the
empty FE-010 / Llama-3.3-70B row is excluded), counted by each Phase 5 model's own tokenizer. The
paid top model's tokenizer differs; that is stated as an uncertainty, not corrected. No API is
called (token counting is an API call and is not used).

Outputs (byte-reproducible, no timestamps):
- `token_stats.csv`: per Phase 5 model, the input and output token distribution;
- `scenarios.csv`: paid cost per scenario (calls x per-call cost) under worst-case and
  measured-distribution per-call costs.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import pandas as pd

from router.settings import LIVE_BUDGET_USD, PAID_TOP_PRICE_USD_PER_MTOK, PHASE5_CSV, REPO_ROOT

OUT = REPO_ROOT / "data" / "live" / "s6_spend_projection"
IN_PRICE, OUT_PRICE = PAID_TOP_PRICE_USD_PER_MTOK          # $5 / $25 per M tokens
BATCH_FACTOR = 0.5                                         # Anthropic Batch API: 50% off
PILOT_TASKS, N_TASKS = 20, 65
MAX_TOKENS_OPTIONS = (4096, 8192, 16000)


def measured() -> pd.DataFrame:
    d = pd.read_csv(PHASE5_CSV)
    return d[d.tokens_output > 0]


def token_stats(d: pd.DataFrame) -> list[dict]:
    rows = []
    for name, g in [("all", d)] + sorted(d.groupby("model_name")):
        row = {"model": name, "n": len(g)}
        for col, tag in (("tokens_input", "in"), ("tokens_output", "out")):
            s = g[col]
            row.update({f"{tag}_mean": round(s.mean(), 1), f"{tag}_p50": int(s.median()),
                        f"{tag}_p90": int(s.quantile(0.9, interpolation="higher")),
                        f"{tag}_max": int(s.max())})
        row["out_at_4096"] = int((g.tokens_output >= 4096).sum())
        rows.append(row)
    return rows


def call_cost(tokens_in: float, tokens_out: float, batch: bool = False) -> float:
    c = (tokens_in * IN_PRICE + tokens_out * OUT_PRICE) / 1e6
    return c * (BATCH_FACTOR if batch else 1.0)


def scenarios(d: pd.DataFrame) -> list[dict]:
    in_max = int(d.tokens_input.max())
    # Output proxies: the measured mean over all five models, and the reasoning model with the
    # longest outputs (Qwen3-32B), as low and high ends of the measured range.
    out_mean_all = d.tokens_output.mean()
    out_mean_long = d.groupby("model_name").tokens_output.mean().max()
    in_mean = d.tokens_input.mean()
    plans = []
    for runs in (2, 3):
        for reuse in (True, False):
            pilot = PILOT_TASKS * 2
            s72 = N_TASKS * runs - (PILOT_TASKS * min(runs, 2) if reuse else 0)
            plans.append({"runs_per_task_s7_2": runs, "pilot_reused_in_s7_2": reuse,
                          "pilot_calls": pilot, "s7_2_new_calls": s72, "total_calls": pilot + s72})
    rows = []
    for p in plans:
        for batch in (False, True):
            r = dict(p, batch=batch)
            for mt in MAX_TOKENS_OPTIONS:
                r[f"worst_usd_max_tokens_{mt}"] = round(p["total_calls"] * call_cost(in_max, mt, batch), 2)
            r["proj_usd_mean_all_models"] = round(p["total_calls"] * call_cost(in_mean, out_mean_all, batch), 2)
            r["proj_usd_mean_longest_model"] = round(p["total_calls"] * call_cost(in_mean, out_mean_long, batch), 2)
            r["fits_budget_worst_4096"] = r["worst_usd_max_tokens_4096"] <= LIVE_BUDGET_USD
            rows.append(r)
    return rows


def max_calls(budget: float, tokens_in: int, max_tokens: int, batch: bool = False) -> int:
    """Calls that fit in `budget` if every call costs its worst case."""
    return math.floor(budget / call_cost(tokens_in, max_tokens, batch))


def _csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("true" if v is True else "false" if v is False else v) for k, v in r.items()})
    return buf.getvalue().encode("utf-8")


def main() -> None:
    d = measured()
    assert len(d) == 324, len(d)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "token_stats.csv").write_bytes(_csv(token_stats(d)))
    (OUT / "scenarios.csv").write_bytes(_csv(scenarios(d)))
    in_max = int(d.tokens_input.max())
    for mt in MAX_TOKENS_OPTIONS:
        print(f"max_tokens {mt}: worst case ${call_cost(in_max, mt):.4f}/call, "
              f"{max_calls(LIVE_BUDGET_USD, in_max, mt)} calls in ${LIVE_BUDGET_USD:.0f}")


if __name__ == "__main__":
    main()
