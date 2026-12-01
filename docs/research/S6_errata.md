# Errata found in S6 (2026-11-30)

The Final Report and Report 6 are frozen and are not edited. These notes correct them.

1. **RQ1 (Report 6).** The model × outcome effect ("chain-of-thought hurts code generation") came
   from an extraction error.
   - Phase 5's extractor treated Qwen3-32B's `<think>` reasoning as code whenever the answer had no
     code fence.
   - Re-running the 325 stored responses through the fixed runner (`data/live/s6_rerun_compare/`)
     turns 23 Qwen3-32B failures into passes (8 → 31).
   - χ² p goes from 1.9 × 10⁻⁵ to 0.40, and the effect is not significant under any zero-test
     treatment (p 0.12–0.40).
2. **API-013 and CSS-012 are not defective.** Their reference solutions pass 12/12 and 8/8. Phase
   5's 60 s limit cut off a Jest run that never exits and a Playwright suite that waits 30 s per
   test.
3. **Some tests check details the prompt does not state.**
   - A blind, text-only audit (`docs/research/S6_audit_spec.md`, `data/live/task_audit.json`) finds
     that 200 of 505 tests require a detail the prompt does not give, and 16 are ambiguous. 42 of
     the 65 tasks have at least one such test.
   - In the Phase 5 re-run and the S6 pilot, stated tests pass 92% of the time and unstated tests
     33%. 86 of the 88 tests that no output passes are unstated.
   - The Phase 5 and Phase 6 pass rates therefore understate how well models follow the prompt,
     and differences between models partly measure who guesses unstated conventions.
   - From S7.3 on, a sensitivity score on stated hidden tests is reported beside the main score.
