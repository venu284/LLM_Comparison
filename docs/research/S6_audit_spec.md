# S6 audit spec: blind prompt–test audit of the 65 benchmark tasks

_Committed: 2026-11-30, before any task is classified. Ruling T2 of the S6 checkpoint 3 review._

## Purpose

Some benchmark tests may check details that the task prompt never states. A competent developer
who follows the prompt could fail such a test without making any error. This audit classifies
every benchmark test as `stated`, `unstated` or `ambiguous`, from the task text and the test code
alone. The final report uses the result for a sensitivity analysis restricted to the tests the
audit does not flag. Nothing in the benchmark is changed.

## Reading restrictions (blindness)

The audit must not see how any model performed, because the audit decides which tests count in
the sensitivity analysis. A choice made after seeing results could be fitted to them.

The auditor may read only:
- `benchmark/tasks/**`;
- `benchmark/tests/**` (test files, Playwright specs and helpers);
- the `test_ids` lists in `data/live/test_split.json`, through a script that prints those ids and
  nothing else. The ids are sorted before use, so their file order (which may follow the
  hidden/visible split) is never seen.

The auditor must not read: anything else under `data/`; `benchmark/solutions/**` (one
implementation would bias verdicts towards `stated`); `benchmark/fixtures/**` (the buggy files are
read only as they appear inside the prompt); `docs/research/S6_spec.md`; any other handover file;
the Phase 5 database or results; any report under `docs/` that discusses model results; other
repository tests or code that could reveal the split file's shape or results. The coverage test is
written self-contained for that reason. The full test suite is run with `--tb=no`, so a failing
data-backed test cannot print result values.

Any slip is reported in the handover Outcome.

## Evidence scope

**Prompt evidence** is the task JSON's `prompt` field. That field contains the TASK text, the
CONSTRAINTS block (the same items as the `constraints` array) and, for bugfix tasks, the BUG
DESCRIPTION and the full buggy CODE. Quotes may come from `prompt` or `constraints`.

Assumption: the model under test receives the `prompt` field and nothing else. The other fields
(`title`, `tags`, `difficulty`, `expected_output`, the separate `bug_description` field,
`test_count`, `reference_solution`, `buggy_file`) are not treated as visible to the developer and
are never cited as evidence. This assumption is not checked against the pipeline, which is outside
the reading scope.

**Test evidence** is the test file plus any helper or local function it calls. A quote may come
from a helper when the check lives there.

## Verdicts

Each test gets exactly one verdict.

- **`stated`**: the prompt states what the test checks, or the check follows necessarily from it.
  The test may use example data of its own (inputs, item names, viewport sizes inside a stated
  range) when the behaviour it checks is stated.
- **`unstated`**: the test needs a specific detail that the prompt does not give, and a reasonable
  implementation that follows the prompt could do it differently. Examples: a label text, an ARIA
  role, a class or id, a `data-testid` not named in the prompt, a status code, a numeric bound, an
  exact string, a key or property name, a file path, a default value, an exact computed CSS value
  that the prompt leaves open.
- **`ambiguous`**: the prompt can reasonably be read either way. Used sparingly; the `note` gives
  both readings.

The verdict judges only whether the prompt tells the developer what the test checks. It does not
judge whether the test is hard, or whether the check is good practice.

### Specific rules

1. **Accessibility.** A role or accessible-name check is `stated` only when the prompt asks for
   that element type or label, or the role follows from it. "A button" gives role `button`; "a
   clickable star" does not. A label given in quotes in the prompt counts as stated text. A label
   implied only loosely (for example "a close button" checked by name `Close`) is `ambiguous` unless
   the name follows necessarily.
2. **Several assertions in one test.** A test is `unstated` if any single detail it needs is
   unstated. `test_evidence` quotes that assertion or selector. Likewise, if no detail is unstated
   but one is ambiguous, the test is `ambiguous`.
3. **Shared setup.** Selectors and helpers that every test in a task uses (for example a selector
   for the root element, or a function that clicks a named button) are judged inside each test that
   uses them. When a shared detail is unstated, every test that depends on it is `unstated`, and
   the `note` says the cause is shared setup.
4. **Bugfix tasks.** Anything visible in the buggy code inside the prompt (labels, test ids, class
   names, element types, messages, function names, exports) counts as stated: a minimal fix keeps
   it, and the constraints ask to preserve existing functionality. Behaviour that the bug
   description or the code makes the intended behaviour counts as stated. A detail that the fix
   itself must invent, and that the prompt does not fix, is `unstated`.
5. **Module contract.** Where the harness saves the output and from which path the test imports
   it is harness-controlled and is not judged. The export form and the exported names (default vs
   named export, `module.exports`, function, type and constant names) are judged:
   - the per-task summary records a `contract` entry: `stated` / `unstated` / `ambiguous`, the
     names the tests import, and the prompt evidence;
   - each test's own verdict judges what that test checks, assuming the module loads. A test that
     itself uses an export or type name that the prompt does not give is `unstated` on that
     ground;
   - a contract detail that every test needs to load (for example the default export) is recorded
     only at task level, so it is not repeated on every test. The sensitivity analysis may drop a
     task whose contract is `unstated`.
6. **Source-text checks** (a test that reads the source and matches a pattern, such as "no `any`
   types"): `stated` when the prompt states the rule the pattern checks. When the pattern is
   narrower or broader than the rule, so that code meeting the rule can fail it, the verdict is
   `ambiguous` with both readings.
7. **"Or equivalent" wording.** If the prompt allows an equivalent and the test accepts only one
   form, the test is `unstated` when a common equivalent would fail it, otherwise `stated`.
8. **Numeric and exact values.** A value the prompt gives (a width, a gap, a status code, a
   message) is stated. A value the prompt leaves open ("light gray", "an error status", "a
   message") checked exactly is `unstated`. A status code that follows from a convention the prompt
   names (for example "201 Created", "404 if not found") is stated only when the prompt names it.
9. **Rendering conventions.** Ordinary consequences of correct code are stated: a stated element
   is in the document, a stated computed style is reported by the browser, React re-renders after
   state changes, a stated JSON body has `application/json`.
10. **Parameterized tests.** A `test.each` or loop-generated title maps to the code that generates
    it; each generated id is judged on its own row of data.

### Amendment 1 (2026-11-30, after reading API-001 to API-007, before writing any verdict)

11. **Default success status.** When the prompt names no success status, a check for `200` is
    `stated` for a request that creates nothing, because `200` is the framework default and the
    prompt gives no reason to choose another code. For a request that creates something (a POST
    that adds a record, registers a user and so on), a `200` or `201` check is `unstated` unless the
    prompt names the code, because both are common.
12. **Ids and seed data.** "Auto-increment the id" does not state the first id. A test that needs
    the first id to be `1` (directly, or by requesting `/x/1`) is `unstated`, with a note that `1`
    is the usual convention. Seed data that the prompt does not give (prices, names, ids of
    seeded records) checked by value is `unstated`.
13. **Required fields.** When the prompt lists fields without saying which are required, a test
    that needs one particular field to be required is `ambiguous`. A test that only needs some
    field to fail validation on an empty body is `stated`.

### Amendment 2 (2026-11-30, after the API and bugfix tasks, before any CSS verdict)

14. **Rule 6 clarified.** When a source-text pattern accepts only one particular property, value
    or syntax among several common ways to meet what the prompt states (for example
    `min-height: 100vh` when the prompt says "fill the viewport height", which `height: 100vh` also
    does), the test is `unstated`, as in rule 7: the specific form is a detail the prompt does not
    give. When the pattern matches the direct, plain translation of the prompt's words, the test is
    `stated`, even if a rarer equivalent would fail. `ambiguous` is kept for prompts whose own
    wording can be read two ways. Re-check: no API or bugfix verdict depended on the old wording
    (the bugfix source checks BF-004, BF-005 and BF-008 match text that the supplied code or the
    plain fix contains).

### Amendment 3 (2026-11-30, after all 65 tasks were classified; annotation only)

15. **Compile coupling in TypeScript test files.** If the harness type-checks a `.ts` test file
    (the harness configuration is outside the reading scope, so this is conditional), one type
    error fails every test in the file. Where a TypeScript test file depends at compile time on an
    unstated or ambiguous type detail (an export name, a field name or type, a fixture shape), the
    task's `contract.note` names that detail and lists the `stated` tests in the same file whose
    result can depend on it. This rule only annotates: no per-test or contract verdict changes,
    because it was written after every task had been seen.

If a later case forces a change to these rules, the change is made in a separate amendment commit
to this file, the tasks already classified are re-checked against it, and the amendment is listed
in the handover Outcome.

## File format: `data/live/task_audit.json`

```json
{
  "rule": "docs/research/S6_audit_spec.md",
  "verdicts": ["stated", "unstated", "ambiguous"],
  "tests": [
    {
      "task_id": "API-001",
      "test_id": "<exactly as in test_split.json>",
      "verdict": "stated | unstated | ambiguous",
      "requirement": "what the test needs, in one line",
      "prompt_evidence": "quoted prompt or constraint text, or null",
      "test_evidence": "quoted assertion or selector",
      "note": "optional, or null"
    }
  ],
  "tasks": {
    "API-001": {
      "n_tests": 5,
      "n_unstated": 0,
      "n_ambiguous": 0,
      "contract": {
        "verdict": "stated | unstated | ambiguous",
        "imports": "what the tests import",
        "prompt_evidence": "quoted text, or null"
      }
    }
  }
}
```

The file contains no hidden/visible split information.

Rules for the evidence fields:
- every `stated` entry has a non-empty `prompt_evidence`;
- every `unstated` and `ambiguous` entry has a non-empty `test_evidence`;
- quotes are copied from the source text; whitespace may be normalised and long quotes may be cut
  with `...` between verbatim pieces.

## Coverage test

`tests/router/test_s6_audit.py` checks that the audit covers every test id in `test_split.json`
exactly once with no extra ids, that every verdict is one of the three values, the evidence rules
above, and that the per-task counts match the entries.
