# S6 spec: the live pilot (pre-registration)

_Written 2026-11-29 on branch `s6-live` (from `main` at `a9e8530`), before any S6 code or run.
Brief: `.claude/handover/2026-11-30-s6-live-pilot.md`. Status: **§1–§3 ruled at the checkpoint 1
review (2026-11-30: S1, S2 (a), S3 (a), S4 (a)); §1.8 (the live-run settings) added after that
ruling. §4–§9 drafted for the checkpoint 2 review (open points P1–P7), ruled at that review
(2026-11-30, with P8 and P9 added); §10 records the rulings and the checkpoint 3 settings.** Each section is committed before
the code or run it governs. A change after a ruling needs a dated entry in the change log (last
section) giving the reason._

Sources read: plan §1 (goals, C3, DP3, SC5), §3 (layout, reuse rule), §4 S6 and S7.2–S7.3, §4a, §6
(R1–R16); CLAIMS S0.1, S0.2, S0.8, S0.9, §3 (DP3), C3, SC5, O14, the constants table;
`pipeline/components/{test_runner,code_extractor,llm_gateway,metrics_collector}.py`,
`pipeline/run_eval.py`, `pipeline/config.{py,yaml}`, `pipeline/analysis/{data,failure_taxonomy}.py`,
`benchmark/{Dockerfile,docker-run.sh,jest.config.js,playwright.config.js,package.json}`,
`benchmark/scripts/run-task.sh`, the test helpers under `benchmark/tests/`,
`router/audit_sandbox/runner.py` (the S1.7 sandbox), `router/sim/stats.py` (`rng`, `STREAM_IDS`),
`router/experiments/s7_frozen.json` and `s7_run.verify`.

Open points list their options and a recommendation (**rec.**). Rules already in force are marked
**(fixed)** with their source. Sections §4–§9 (live pool, spend plan, pilot, DP3's rule, cache and
call log, the user's pre-call checklist) were written at checkpoint 2, before any live call.

---

## 0. Facts this spec rests on (measured 2026-11-29, no model output executed)

- **Docker** 29.9.3 is running. The local image `llm-webdev-benchmark:latest` is
  `sha256:518d463199dda9f649a0f5d8c6df49f118c43ea46c2c138fcceb2d76fd4f6fc9`, arm64, created
  2026-04-25 18:31 UTC (the Phase 5 collection window). It has node v20.20.2, Jest 29.7.0 and
  Playwright 1.59.1 with chromium build 1217. It has **no `python3`**.
- The benchmark content (`tests/`, `tasks/`, `solutions/`, `fixtures/`, `scripts/`, `Dockerfile`,
  `package-lock.json`, `jest.config.js`) was last changed in git on 2026-04-05 (`323609f`), before
  that image was built.
- The Playwright browsers are under `/root/.cache/ms-playwright`; `/root` is mode 700, so a
  non-root user cannot reach them (checked with `--user 65534:65534`: "Permission denied").
- The tests load the candidate file by a path relative to the test file:
  `../../solutions/<category>/<TASK><ext>` (Jest `require`/`import`, CSS `readFileSync`, Playwright
  `file://` URL), and the bugfix helper needs exactly one `<TASK>.fixed.*` file in
  `solutions/bugfix/`.
- 65 tasks; declared `test_count` from 5 to 13 per task, 505 in total (16 tasks have 5).
- Phase 5: `data/phase5_results.csv` has 325 rows (5 models × 65 tasks × 1 run);
  `external/phase5/raw_responses.jsonl` has 325 rows, one of them empty (FE-010, Llama-3.3-70B), so
  **324 stored responses** have text. 65 contain `<think>`. 63 rows have `tests_total = 0`;
  API-013 and CSS-012 have `tests_total = 0` for all 5 models.
- The S7 freeze pins `router/sim/selection.py`, the MiniLM pin and the cell predictor. It does not
  pin `router/sim/stats.py`; the S7 streams (40–46) and the S2 streams it records keep their ids.

---

## 1. Runner fixes (S6.1 and §4a "before S6")

Every item has a unit test. Tests that need Docker are marked and skipped when the daemon is down;
every test that checks a command line runs without Docker.

### 1.1 The sandbox (§4a item 8; the brief's untrusted-code rule) (fixed: brief)

Model outputs **and** the benchmark's own test code run only in a container started with:
`--rm`, `--network none`, `--user 65534:65534`, `--read-only`, `--cpus`, `--memory` with
`--memory-swap` equal to it, `--pids-limit`, `--cap-drop ALL`, `--security-opt no-new-privileges`,
`--name <unique>`, and tmpfs mounts only where the harness writes. No host path is mounted, and no
host environment variable is passed: the container starts `env -i` with a fixed list. The candidate
file reaches the container as a JSON payload on stdin, as in the S1.7 sandbox.

`router/live/sandbox.py` builds the command (`docker_args`) and refuses to start a command that
lacks any of the flags above or carries a mount, volume, env or host-network flag (`check_args`,
called before every start). A test asserts both on the built command, with no Docker needed.

**Write paths under a read-only root.** tmpfs (owner 65534) on:
- `/benchmark/solutions/<category>` for the task's category only, so the candidate lands at exactly
  the path Phase 5 used and is the only file there (the bugfix helper's "exactly one `.fixed.`
  file" holds);
- `/tmp` (Jest cache via `--cacheDirectory`, the reporter JSON, Playwright's `--output`, `HOME`);
- `/dev/shm` stays Docker's default tmpfs, sized with `--shm-size 1g` as Phase 5 did (chromium).

**Limits. Open point S1 (rec. (a)). Ruled 2026-11-30: (a), with the live-run settings of §1.8.**
(a) `--cpus 2 --memory 2g --pids-limit 512`; an in-container timeout of **120 s** on the test
command, and a host wall limit of 180 s after which the container is killed by name. The measured
duration is recorded per output, so the count of outputs that would have exceeded Phase 5's 60 s
is reported (§2.5).
(b) Phase 5's 60 s, unchanged. This keeps timing comparable but cannot separate a slow harness from
a hung candidate.

### 1.2 The image: a derived image built from the local Phase 5 image, tagged by content hash (§4a item 7)

**Open point S2 (rec. (a)). Ruled 2026-11-30: (a).** A rebuild anywhere else is logged as a
deviation.
(a) **Derived image, no download.** `benchmark/Dockerfile.s6` starts `FROM` the local Phase 5 image
and adds one layer. BuildKit resolves `FROM sha256:<id>` against a registry (tried 2026-11-29: "pull
access denied"), so the Dockerfile names the local tag `llm-webdev-benchmark:s6-base`, which
`ensure_image` sets from the full id and checks against it before building with `--pull=false`.
After the build, the new image's layer list must start with the base's layer list, or the image is
removed and the step fails. The layer:
- moves the browsers to `/opt/ms-playwright`, readable by all, with `PLAYWRIGHT_BROWSERS_PATH` set;
- copies the current `tests/`, `tasks/`, `solutions/`, `fixtures/`, `scripts/` and the Jest,
  Playwright and TypeScript configs over the old ones;
- adds the boot program `/opt/s6/boot.js` (node, since the image has no python).

Node modules, node and chromium stay byte-identical to Phase 5's, so the S6.6 re-run changes the
runner and nothing else. The build must resolve the base locally; a build that tries a registry pull
fails the step (checked, not assumed). The base is pinned by image id; it is not reproducible from
`benchmark/Dockerfile` alone, since that file names `node:20-slim` without a digest and runs
`apt` through `playwright install --with-deps`. This is recorded as a limitation.
(b) Rebuild from `benchmark/Dockerfile` with `node:20-slim@sha256:<digest>`. Needs a network pull,
and `apt` packages cannot be pinned there, so chromium's system libraries may differ from Phase 5's.

**The tag.** `llm-webdev-benchmark:s6-<first 12 hex of the hash>`, where the hash is SHA-256 over
the base image id, `Dockerfile.s6`, `boot.js`, and every file the Dockerfile copies (sorted
repo-relative path and bytes). The image is built when that tag is missing, and is built **before**
any timing starts (§4a item 6). A change to any copied file changes the tag and forces a rebuild.
A test checks that the hash changes when one byte of a test file changes and does not change when
an uncopied file does.

**The base, as recorded 2026-11-30** (the S2 ruling asks for it here). Image id
`sha256:518d463199dda9f649a0f5d8c6df49f118c43ea46c2c138fcceb2d76fd4f6fc9`, 16 layers (`RootFS.Layers`,
in order):

```
06dbd32a0ef94a7dff6c2d8afa5a3ed83c165f8c629c1a9fd6f3451d3ec9be37
5d35a8bde478e4cea566a1e2ac4fa78c1ddbe03095a2e856695e16d699eb00e1
ddd993a13f56ad4c23fc40ba5f46ea9b10b7177c9acbfb7bf5ea3c3f9c45c220
360eb4ed985bd00dffb3981cc27990079c7211b6c7855753e8a3ee8eb813fe30
3c9d5e10afb785dd643750be9b20898fafdb71f43edb85760ed93b2c686789b5
c33392d4d7e7dab87f99d0092f31bae79b563cb069fbbd57dbfbcba6340b2a0b
d4a9321a6ef4adf8f42097a70d6141bed364442433e2e2c4b57e1c6e4098fb88
c33777471a549a9700a202ed7c962aa655af85d9b4c209f8ce2ee5f060cfa1ed
1237ce715ac4b98da28a6a773156f87261050fbb537d9b517369658c9d9459af
568078a9f724d6c4e16f84d2fc512d629c1e52f072f7b5315086d127f50e15b5
bcdc388da4c27b117cf1ca4e23cb0a5e29fb88ee701d356b6a981fe61ae049a6
6c523e03bbcc013ecdfc2a76eaa5c6baf9f16acd85f9ed798c04d362c2430715
48bd7c5a94dac94cafe37b874701fc0b9ca7da6596846d266e55e9caefa70cef
60d404ab4d315aea276c149905bf03fdd0001424eac3f1fdc88e64abd1eb35f5
861297fe418068fbfcfdb1fc860de0d1e475865f36872419ef274f94ee6ef1af
058f3d265b1df6a9e4f19f0472393a361b8be597e78777aa82c69aead04cb2c8
```

The S6.6 image `llm-webdev-benchmark:s6-a96b0134b726` (id `sha256:9a9411e7…10c1eb`, 27 layers) starts
with these 16. `ensure_image` checks this prefix on every build (§1.2 (a)).

### 1.3 The boot program and the reporters (S6.2 inputs)

`boot.js` reads `{"task_id", "category", "target", "code", "timeout_s"}` from stdin, writes `code`
to `target` (the Phase 5 path), runs the task's test command with a JSON reporter, and prints one
line `@@S6RESULT@@{...}` holding the exit code, `timed_out`, the elapsed seconds, the reporter's
JSON, and the last 8,000 characters of stdout and stderr.

- **Jest** (FE, API, TS, BF, CSS-001–009):
  `npx jest <test file> --runInBand --json --outputFile=/tmp/report.json --cacheDirectory=/tmp/jest
  --ci`. Bugfix runs keep `BUGFIX_VARIANT=fixed`.
- **Playwright** (CSS-010–013): `npx playwright test <spec> --reporter=json --output=/tmp/pw`, with
  the JSON written to `/tmp/report.json` through `PLAYWRIGHT_JSON_OUTPUT_NAME`.

The test file chosen per task is the one `scripts/run-task.sh` chooses (unchanged).

### 1.4 `CodeExtractor` fixes (§4a items 4–5)

- **`<think>` stripping.** Before extraction, every `<think>…</think>` block is removed (case-
  insensitive, across lines). An opening `<think>` with no closing tag means the answer was cut off
  inside its reasoning: everything from that tag on is removed, and if nothing is left the
  extraction fails with `failure_reason = "unterminated <think>"` (a response that is only closed
  reasoning blocks fails with "Only reasoning, no answer"). The result records
  `think_stripped` (true/false). Tests: closed block, two blocks, unterminated block, no block
  (output unchanged), and a fenced code block that follows a block.
- **Per-attempt temp files.** Each `CodeExtractor` instance owns a fresh directory from
  `tempfile.mkdtemp` under the configured temp dir; each attempt writes
  `<task>_<model>_<counter><ext>` inside it. `cleanup()` deletes only that directory. Test: two
  extractors on the same task and model write different files, and one's cleanup leaves the other's
  file in place and leaves unrelated files in the temp dir.

### 1.5 `TestRunner` fixes (§4a item 6)

`pipeline/components/test_runner.py` keeps its public shape and gets:
- `model_name` as a parameter of `run` (it was always `"unknown"`);
- `run_async`, which wraps `run` in `asyncio.to_thread`;
- execution through `router/live/sandbox.py` (§1.1): `docker run --name`, and `docker kill <name>`
  when the host wall limit fires;
- the image ensured (§1.2) before the timer starts.

`TestResult` gains the structured per-test list and the fields of §2. The old text parser stays
only as `legacy_parse` for comparisons; it no longer decides any new result. Tests run on stubbed
subprocess calls (no Docker): the name and kill on timeout, the model name passed through, the
image ensured before the clock starts, and `run_async` returning the same result as `run`.

**`docker-run.sh`.** Its `eval`, `eval-all`, `task` and `validate` commands now call
`pipeline/venv/bin/python -m router.live.sandbox …`, so the shell script cannot start an
unsandboxed container; `build` builds the derived image. One code path checks the flags.

### 1.6 Failure fields and the true test count (§4a items 2–3)

New runs record (S6.2 schema, §2.2): `failure_mode`, `runner_error`, `llm_error`,
`extraction_method`, `tests_collected` (what the reporter collected, 0 when nothing ran) and
`tests_expected` (from the split manifest). When no code was extracted or the model call failed,
`tests_collected = 0`; `task.test_count` is never written as a count of tests that ran.
`run_eval.py`'s failure builders get the same change (they now record 0). Tests: one per
`failure_mode` value, built from canned reporter output.

### 1.7 Per-provider `temperature` (S6.1)

`ModelConfig` gets `temperature_supported: bool = True`. `LLMGateway.query_single` passes
`temperature` only when the model supports it, and records whether it was sent. The plan records
that the Anthropic API version of 2026-10-21 rejects `temperature` for the paid top model; whether
each live-pool model accepts it is confirmed from provider documentation at checkpoint 2 and written
into the registry (§4). Tests stub `litellm.acompletion` (no network) and assert the keyword is
absent for a model marked unsupported and present otherwise. No API call is made in S6.1.

### 1.8 The live-run settings (S1 ruling, 2026-11-30)

Two settings profiles, passed to `boot.js` in the payload as `"profile"`. The Jest and Playwright
config files are not edited, so the profile lives in `boot.js` (which the image hash covers), and the
S6.6 settings stay reproducible.

| | `p5` (S6.6, Phase 5-comparable) | `live` (S6.4 onward: the pilot, S7.2) |
|---|---|---|
| Container and host limits | 120 s in the container, 180 s on the host | the same |
| Jest | as §1.3 | as §1.3 plus `--forceExit` |
| Playwright per-test timeout | the default, 30 s | `--timeout=<T_PW ms>`, `T_PW` below |
| Used by | `s6_reference`, `s6_rerun_*`, `s6_diag_long_timeout` (as run; not re-run) | every new collection from here on, and the reference rerun below |

A payload without `"profile"` means `p5`, so the S6.6 commands are unchanged. A unit test (no
Docker) asserts that the `live` profile's command carries `--forceExit` (Jest) and
`--timeout=<T_PW ms>` (Playwright), and that `p5` carries neither.

**`T_PW`, the Playwright per-test timeout (rule fixed before the measurement).**
`T_PW = max(10 s, ceil(5 × d_max))`, rounded up to the whole second, where `d_max` is the largest
per-test duration reported by the reporters (Jest `assertionResults[].duration`, Playwright
`results[].duration` of the final attempt) over **all 505 tests** of the 65 reference solutions.
The Playwright-only maximum is reported next to it. Taking the maximum over all 505 tests (not only
CSS-010–013) is the literal reading of "the slowest reference test" and can only make `T_PW` larger.

**The timing run, `s6_reference_timing`.** The 65 reference solutions under the `p5` profile,
recording each test's reported duration. It reads no model output and makes no API call. The host
is kept awake for the run (`caffeinate -i`), and a run whose in-container `elapsed_s` exceeds its
host `container_s` by more than 5 s is flagged as touched by host sleep and repeated; durations
from a flagged run are not used. `T_PW` and `d_max` are written into this section with the run's
commit.

**The live reference rerun, `s6_reference_live`.** The 65 reference solutions under the `live`
profile. It must pass 65 of 65 with every collected id equal to the manifest's ids for that task
(505 in all, §3.3). A reference that fails, or a changed id set, stops the step: it is reported, and
no live call is made until it is resolved and ruled.

**Measured 2026-11-30** (both runs on image `llm-webdev-benchmark:s6-5cdad58d9b6f`, id
`sha256:b6583e0d…25191a3`, 27 layers starting with the base's 16; the tag changed from S6.6's
`s6-a96b0134b726` only because `boot.js` gained the profile, and the `p5` command is unchanged):
- `s6_reference_timing`: 65 of 65 pass, 505 tests, no host-sleep flag. `d_max` = 359 ms (CSS-012,
  "clicking label 2 hides content 1"), which is also the Playwright maximum. 5 × 359 ms = 1.8 s, so
  **`T_PW` = 10 s** (the floor). Stored in `data/live/s6_reference_timing/pw_timeout.json`.
- `s6_reference_live`: **65 of 65 pass**, every task's collected ids equal the manifest's (505, none
  unexpected), no host-sleep flag. The logged commands show `--forceExit` on all 61 Jest runs and
  `--timeout=10000` on all 4 Playwright runs. Container time 61 s in total, 2.3 s at most.

**Durations and raw reports.** Durations go to `collection_log.jsonl` only (§2.3 keeps them out of
the CSVs). From these two runs on, each run's raw reporter JSON is stored as
`data/live/<collection>/reports.jsonl.gz`: one line per output, `{key, report}`, sorted by key,
written with gzip `mtime = 0` so the file is byte-reproducible. (The reviewer ruled this from
checkpoint 3; starting with these runs costs nothing and lets `tests.csv` be rebuilt from storage.)

---

## 2. Structured results (S6.2) and the Phase 5 re-run (S6.6)

### 2.1 Stable test ids

A test id is `<TASK>::<title path>`, the title path being the describe titles and the test title
joined by ` › `.
- **Jest:** the assertion's `ancestorTitles` and `title`.
- **Playwright:** the nested suite titles below the file and the spec title.

The id carries no file path, line number, duration or position. Ids must be unique within a task:
the build of the split manifest (§3) fails on a duplicate, and does not number duplicates silently.

### 2.2 States and run-level fields

**Per test**, one of:

| State | Meaning | Jest source | Playwright source |
|---|---|---|---|
| `passed` | ran and passed | `passed` | `passed` (final result) |
| `failed` | ran and failed | `failed` | `failed`, `timedOut` |
| `skipped` | collected, not run by the suite's own choice | `pending`, `skipped`, `todo`, `disabled` | `skipped` |
| `error` | in the manifest but absent from the report, or the suite failed to load, the run timed out or the runner failed | missing, or `testExecError` | missing, `interrupted`, or a top-level error |

**A run that hits its time limit after the reporter wrote a complete report** (Jest writes its JSON
when the tests finish, then waits for open handles) keeps the reported states, with
`runner_error = did_not_exit`. Only a time-out with no report makes every expected test `error`
(`failure_mode = timeout`).

A test the reporter returns that is **not** in the manifest is counted in `tests_unexpected` and
stored with its state; it is never graded. Only `passed` counts as a pass in any grade.

**Per output** (one row): `collection`, `task_id`, `model_name`, `run_number`, `source`,
`extraction_method`, `extraction_success`, `think_stripped`, `executed`, `tests_expected`,
`tests_collected`, `tests_unexpected`, counts per state, `full_pass` (every expected test passed),
`hidden_pass` and `visible_pass_f0.1` … `visible_pass_f0.4` (the §3 split, below),
`failure_mode`, `runner_error` (short class, e.g. `timeout`, `suite_load`, `docker`), `llm_error`,
`image_tag`.

**The split fields** (added at checkpoint 2, as the reviewer ruled):
- `hidden_pass`: every test in the task's hidden pool has state `passed`. It does not depend on f.
- `visible_pass_f<x>` for nominal `x` in {0.1, 0.2, 0.3, 0.4} (S4 (a)): every test in the visible
  set at that level (`k` = the largest with `k/n ≤ x`, §3.2) has state `passed`. **When `k = 0` the
  field is empty (no verifier signal), never true:** "all of zero tests passed" would be a vacuous
  pass and would count as a false pass in C3's curve.
- `error`, `skipped` and a missing test count as not passed. An output that was not executed
  (`extraction_failed`, `empty_response`, `llm_error`) has `hidden_pass = false` and every
  `visible_pass_f<x>` with `k ≥ 1` false: the verifier sees no passing test.
- The fields are a pure function of `tests.csv` and the manifest. The existing collections
  (`s6_reference`, `s6_rerun_*`, `s6_diag_long_timeout`) get them by a rebuild from their own
  `tests.csv`, with no execution; every other column stays byte-identical, and a test checks it.

**`failure_mode`** for new runs: `passed`, `tests_failed`, `suite_error` (the suite did not load or
collected nothing, e.g. a compile or import error in the candidate), `timeout`, `runner_error`
(Docker or harness failure, not the candidate), `extraction_failed`, `empty_response`, `llm_error`.
`truncated_output` is recorded as a separate boolean (`tokens_output ≥ max_tokens`) when token
counts are known, not as a mode, because a truncated answer can still pass.

### 2.3 Where results are stored (R5) (fixed: brief)

New files only, under `data/live/<collection>/`:
- `outputs.csv`, one row per output (§2.2);
- `tests.csv`, one row per output × test: the output key, `test_id`, `state`;
- `collection_log.jsonl`, the only file with timestamps and durations: the start and end time per
  output, the elapsed seconds, the image tag, the exit code, and the stdout and stderr tails with
  failure messages.

The two CSVs are sorted by key, hold no timestamp, duration, absolute host path or failure message,
and are byte-identical when rebuilt from the same reporter JSON. A test rebuilds them twice from
fixture reports and compares bytes. Nothing is written to the Phase 5 `runs` table, to
`data/phase5_results.csv`, or through `pipeline/components/results_storage.py`. The new run writer
is `router/live/results.py`.

### 2.4 The reference run (before the split manifest)

All 65 reference solutions are sent through the sandbox exactly as a candidate would be (§1.3).
This validates the sandbox and enumerates the collected test ids, which the split manifest (§3)
needs. Every reference must collect at least its declared `test_count` and pass every collected
test. A reference that does not is a sandbox or task defect: it is investigated and reported, never
dropped silently. Collected counts that differ from `test_count` are listed. The run is stored as
collection `s6_reference`. This run reads no model output.

### 2.5 The Phase 5 re-run (S6.6)

Runs **after** the split manifest is committed (§3.4).
- **Input:** `external/phase5/raw_responses.jsonl`, read-only. 325 rows are accounted for: the empty
  FE-010 / Llama-3.3-70B row is stored with `failure_mode = empty_response`, `executed = false`;
  the other 324 are extracted and executed.
- **Two extraction variants (rec.), as two collections:**
  - `s6_rerun_p5extract`: Phase 5's extractor behaviour (no `<think>` stripping);
  - `s6_rerun_fixed`: the fixed extractor (§1.4).

  Both run through the same sandboxed runner, so a change against Phase 5 can be split into the
  runner's part and the extraction fix's part. Where the two variants extract byte-identical code,
  the second execution is skipped and the first one's per-test result is reused, recorded as
  `reused_from` in the log.
- **Outputs:** per-test results in `data/live/s6_rerun_*/`; a comparison table against
  `data/phase5_results.csv` (pass/fail and test counts per row: same, changed, and why).
- **API-013 and CSS-012 (§4a item 1).** The references first, then the 10 stored outputs, with the
  elapsed time, exit code, reporter errors and open-handle or "did not exit" messages recorded. The
  question is what made all 10 collect 0 tests in Phase 5. Candidate causes are tested, not named;
  one testable candidate is Phase 5's 60 s subprocess timeout, which included container start and
  returned `tests_total = 0` with a `runner_error` that the CSV does not keep. The old unsandboxed
  `docker-run.sh` is not used to reproduce anything.
- **RQ1.** The Phase 6 RQ1 test (model × outcome χ²) is recomputed under `keep`, `drop_all` and
  `drop_artifactual` on the re-run's outcomes, next to the frozen numbers, in a new file. Whether
  `drop_artifactual` should still drop API-013 and CSS-012 is stated from the evidence. The frozen
  snapshot and the published numbers are not edited.

---

## 3. The hidden/visible test split (S6.3)

### 3.1 What is fixed (fixed: plan S6.3, R1, S0.1, C3; brief)

- The full suite runs once per output; the split is applied afterwards.
- The **hidden grader pool is reserved first**; the visible pool is drawn from what is left. Live
  acceptance (S0.1) means passing every hidden test. The verifier sees only visible tests, and the
  two sets are disjoint (R1).
- The manifest and its seed are committed **before any of the 324 stored outputs is executed**
  (stricter than the brief's "before any per-test result is inspected"), and before any live call.
  The commit order shows it. The manifest is built from the reference run's test ids (§2.4) and the
  test files alone; no model output's result is read.
- Randomness: `stats.rng(GATE_SEED = 0, "s6_test_split", task_index)`, stream id **50**, where
  `task_index` is the task's position in the sorted list of the 65 task ids. The stream is
  registered in `stats.STREAM_IDS` and in the `stats` module table in the commit that first uses it.

### 3.2 How a task's tests are split

Per task: sort the test ids; draw one permutation with the task's generator; the first `h` ids are
the **hidden pool**; the rest, in permutation order, is the **visible order**. The visible set at
level `k` is the first `k` ids of the visible order (nested, so a larger set always contains a
smaller one). The visible fraction is `f = k / n`, where `n` is the task's collected test count.

**Open point S3: the hidden pool size (rec. (a)). Ruled 2026-11-30: (a), as built.** The size sets how strict live ground truth is:
a larger hidden pool is closer to "the full suite passes"; a smaller one leaves room for more
visible levels. The full-suite pass is stored as well and reported as a sensitivity check under
every option.

| Option | Hidden `h` | Visible pool | At n = 5 | At n = 13 |
|---|---|---|---|---|
| (a) half, rounded up | `ceil(n/2)` | `floor(n/2)` | 3 hidden, f ∈ {0, 0.2, 0.4} | 7 hidden, f up to 6/13 = 0.46 |
| (b) 60% | `ceil(0.6 n)` | the rest | 3 hidden, f up to 0.4 | 8 hidden, f up to 5/13 = 0.38 |
| (c) a fixed 3 | 3 | `n − 3` | 3 hidden, f up to 0.4 | 3 hidden, f up to 10/13 = 0.77 |

- (a) keeps at least 3 hidden tests for every task (n ≥ 5) and keeps the hidden pool at about half
  the suite, so acceptance stays close to the full suite's on every task. It gives 2–6 visible
  levels per task.
- (c) gives the widest f range on large tasks but grades a 13-test task on 3 tests, a much weaker
  ground truth there than on a 5-test task.
- **Rejected:** grading on the complement of the visible set. The ground truth would then change
  with f, and no pool would be reserved first.

**Open point S4: pooling f across tasks (rec. (a)). Ruled 2026-11-30: (a),** with the number of
tasks that have at least one visible test reported at each f (18 at 0.1).
(a) Report the curve at the nominal grid {0.1, 0.2, 0.3, 0.4}. Each task contributes at the largest
`k` with `k/n ≤` the nominal value. The achievable `f` per task is recorded in the manifest, and the
analysis states the mean achieved `f` per nominal level.
(b) Report at `k` (the number of visible tests) instead of `f`. Simpler, but tasks of different
sizes are then not comparable.

**Too few tests.** A task with `n < 4` collected tests would have at most one visible level under
(a); it is listed and reported only at `f = 0` (no verifier signal). With the declared counts no
task is below 5; the rule is applied to the collected counts from §2.4.

### 3.3 The manifest

`data/live/test_split.json` records the rule, the option ruled, `GATE_SEED`, the stream name and
id, and per task: `n`, the sorted test ids, the hidden ids, the visible order, and the achievable
`f` values. Its SHA-256 is written into this spec in the same commit. A test rebuilds it from the
reference run's ids and compares bytes, checks that hidden and visible are disjoint and cover every
id, and checks that the visible sets are nested.

**Built 2026-11-29** (`python -m router.experiments.s6_collect split`), from the `s6_reference`
test ids, with options S3 (a) and S4 (a) (the recommendations; not yet ruled, see §3.4 step 4):
`data/live/test_split.json`, SHA-256
`1b402381c6a07541c26feb12de321987d54168d982834fbe74ec1743c21fe4d4`.
- 65 tasks, 505 tests, 270 hidden, 235 in the visible pools.
- Visible pool size per task: 2 tests (16 tasks), 3 (16), 4 (15), 5 (13), 6 (5). Every task has
  n ≥ 5, so all 65 are in the curve.
- Achieved f per nominal level:

  | Nominal f | Tasks with ≥ 1 visible test | Mean achieved f | Range |
  |---|---|---|---|
  | 0.1 | 18 (those with n ≥ 10) | 0.026 | 0–0.100 |
  | 0.2 | 65 | 0.167 | 0.111–0.200 |
  | 0.3 | 65 | 0.233 | 0.167–0.300 |
  | 0.4 | 65 | 0.363 | 0.286–0.400 |

  At 0.1, the other 47 tasks have no visible test and so no verifier signal.

### 3.4 Order of commits at checkpoint 1

1. This spec, §1–§3.
2. The S6.1 fixes with their tests (no model output run).
3. The S6.2 writer, the derived image and the reference run (`s6_reference`; reads no model
   output).
4. The split manifest, its seed and stream registration, with its SHA-256 in this spec. **The
   S3/S4 options used are the recommendations, unless the user has ruled otherwise by then; a later
   ruling that changes them rebuilds the manifest before any live call, with a change-log entry.**
5. The S6.6 re-run, its comparison and the API-013/CSS-012 and RQ1 findings.

---

## 4. The live pool (S0.9, SC5; S6.4)

### 4.1 What the provider pages say (read 2026-11-29; nothing from memory)

Every fact below was read from the page named, on 2026-11-29. "Not confirmed" means the public page
did not show it; it is not filled from memory or third-party sites.

| Model id | Provider | Status on the page | Size (page) | Published paid price, $/M in / out | Reasoning | Code-specialised | Source |
|---|---|---|---|---|---|---|---|
| `openai/gpt-oss-20b` | Groq | production | 20B MoE, 3.6B active | 0.075 / 0.30 | yes (low/medium/high) | no | console.groq.com/docs/models; /docs/model/openai/gpt-oss-20b |
| `openai/gpt-oss-120b` | Groq | production | not stated (120B in the name) | 0.15 / 0.60 | yes (low/medium/high) | no | console.groq.com/docs/models; /docs/model/openai/gpt-oss-120b |
| `qwen/qwen3.8-27b` | Groq | **preview** ("not intended for production use") | 27B | 0.80 / 4.00 | yes (thinking mode, `reasoning_effort`) | no ("strong agentic coding", not labelled code-specialised) | console.groq.com/docs/model/qwen/qwen3.8-27b |
| `gemini-3.1-flash-lite` | Google AI Studio | free tier: yes | not published | 0.25 / 1.50 (text) | not checked | no | aistudio.google.com/docs/pricing |
| `gemini-2.5-flash-lite` | Google AI Studio | free tier: yes | not published | 0.10 / 0.40 (text) | not checked | no | aistudio.google.com/docs/pricing |
| `gemini-3.5-flash-lite` | Google AI Studio | free tier: yes | not published | 0.30 / 2.50 | not checked | no | aistudio.google.com/docs/pricing |
| `claude-opus-4-6` | Anthropic | **active, retirement "not sooner than February 5, 2027"** | — | 5 / 25; batch 2.50 / 12.50; cache hit 0.50 | adaptive thinking, off unless set (from the Anthropic API reference cached 2026-11-03, not re-read this session) | no | platform.claude.com/docs/en/about-claude/pricing; /model-deprecations |

Facts that change the S0.9 plan:
- **Four of the five Phase 5 models are gone for free and developer accounts.** Groq's deprecations
  page lists `qwen/qwen3-32b` and `meta-llama/llama-4-scout-17b-16e-instruct` shut down 2026-07-17,
  and `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` shut down 2026-08-16 ("apply to free and
  developer-tier usage"; the Llama ids still appear as production with "Contact Sales", so no
  published price). Only `openai/gpt-oss-120b` carries over, so **the live pool cannot repeat
  Phase 5's pool**, and Phase 5 rows link to the live pool through GPT-OSS-120B only.
- Groq's preview models turn over quickly: `qwen/qwen3.6-27b` was shut down 2026-09-14 in favour of
  `qwen/qwen3.8-27b`. A collection on a preview model must finish while the id is served.
- `minimaxai/minimax-m2.7` (Groq, preview, 229B MoE, described as built for software engineering)
  is marked Enterprise-only with no price, so it is not usable.
- **Mistral:** "Free mode … doesn't include API access" (docs.mistral.ai/deployment/ai-studio/tier).
  Codestral 25.08's API id and price were not shown (docs.mistral.ai models page; mistral.ai/pricing
  lists only Mistral Large at $0.5 / $1.5). Devstral ids are listed as retired.
- **Cerebras:** `gpt-oss-120b` and `qwen-3.8-27b`, the same two models as Groq. Access is a one-time
  $5 credit that needs a payment method and expires after 30 days; per-token prices were not
  readable (www.cerebras.ai/pricing). It adds a provider, not a model.
- **OpenRouter:** the catalogue page and the API listing did not render a usable list of `:free`
  models (two fetches). Not confirmed.
- **Anthropic API version:** the installed LiteLLM 1.83.3 sends `anthropic-version: 2023-06-01` in
  its Anthropic client (7 occurrences in `litellm/llms/anthropic/`). On that version Opus 4.6 accepts
  `temperature`; on `2026-10-21` it is a 400. Which header the gateway's call path sends is
  confirmed in S6.4 by a stubbed-transport test, not assumed.

Opus's `temperature` is decided per call path: the Batch API may go through a different client
from LiteLLM's messages client, with a different version header, where `temperature` is a 400.
Each path's header is confirmed at S6.4 by a stubbed-transport test, and `temperature_sent` is
recorded per call.

**Free-tier quotas.** Groq's public rate-limit page shows only the **Developer plan** base limits
(for `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`: 30 RPM, 1K RPD, 8K TPM, 200K
TPD) and says the free-tier values are on the account's limits page. Google's rate-limit page gave
free-tier figures for none of the models above. **The free-tier quotas are not confirmed; the user
reads them from each console before calls start (§9 checklist).**

**Terms.**
- Groq Services Agreement: no clause on benchmarking or publishing results; §4.2 says Groq does not
  use inputs or outputs for training; §6.3(e) forbids using the service to build competing offerings.
- Gemini API terms: unpaid services' prompts and responses are used "to provide, improve, and
  develop" Google's products and may be read by human reviewers; "You may not use the Services to
  develop models that compete with the Services"; no clause on benchmarking; 18+; in the EEA,
  Switzerland and the UK only paid services may be offered to users.
- Anthropic's commercial terms were not read in this session (the paid top model is fixed by S0.9).

No term read forbids running a benchmark and publishing its results. Fitting a router's calibration
tables on outputs is not training a competing model, but that reading is the user's to accept.

### 4.2 The S0.9 requirements against the candidates

The price of a rung is the published output price (input in brackets), the order `prices.price_order`
uses. "Neighbouring rungs" is read as consecutive models of the calibration ladder in price order.

**Open point P1: the live pool (rec. (a)).** No option meets every S0.9 requirement, because no
free code-specialised model was confirmed on any provider page. Each option lists what it misses.

(a) **Calibration ladder:** `openai/gpt-oss-120b` (Groq, free) → `qwen/qwen3.8-27b` (Groq, free,
preview) → `claude-opus-4-6` (paid). Gaps: ×6.7 [×5.3] and ×6.25 [×6.25].
**Held out (2):** `openai/gpt-oss-20b` (Groq; sibling of gpt-oss-120b, so onboarding with a sibling
prior) and `gemini-3.1-flash-lite` (Google; a new family and provider, no sibling).
- Met: 4 free models (SC5 needs 3); families GPT-OSS, Qwen, Gemini, Claude; providers Groq, Google,
  Anthropic; reasoning models (both GPT-OSS, Qwen); a published paid price for every model; the 3×
  gap on the calibration ladder.
- **Missed:** a code-specialised model. The free calibration models come from one provider
  (Groq); Google enters only as a held-out model. **The S0.9 tier table does not hold:** the
  cheapest calibration rung, gpt-oss-120b, is the ≥ 100B MoE of the *Large open* row; the middle
  rung, qwen3.8-27b (27B dense), is below the *Mid* row's 30–70B; no *Small*-tier model is in
  calibration (gpt-oss-20b, the only one, is held out). Price order and size order disagree on the
  free models, so the ladder follows price. The held-out models sit inside the ladder's price
  range (gpt-oss-20b at 0.30, below the bottom rung; gemini at 1.50, between rungs 1 and 2), so the
  3× rule holds for the ladder but not for the pool as a whole.

(b) **All five free models in the calibration pool**, ordered by price: gpt-oss-20b 0.30 →
gpt-oss-120b 0.60 (×2.0) → gemini-3.1-flash-lite 1.50 (×2.5) → qwen3.8-27b 4.00 (×2.67) → Opus 25
(×6.25), with no free model held out, or one held out from the middle.
- Met: two free providers in calibration; SC5; a *Small* model (gpt-oss-20b) in calibration.
- Missed: the 3× gap at three neighbours, the code-specialised model, the held-out models (S0.9
  asks for 1–2), and the *Mid* row (qwen3.8-27b is 27B; gemini's size is not published).

(c) **Add a paid code-specialised model** (Mistral Codestral on pay-as-you-go) to (a).
- Met: every requirement, if its price and id are confirmed.
- Missed now: its id and price were not published on the pages read, Mistral has no free API, and its
  spend comes out of the same $20 (§5).

**Rec. (a).** It keeps a clean 3-rung ladder and the S0.9 held-out design. The code-specialised
requirement cannot be met by a free model with what is confirmed today; (c) can be added later if the
user confirms Codestral's price and accepts the spend. This is a change to CLAIMS S0.9 (the
code-specialised model, the tier table, and free calibration models from one provider) for the
reviewer and user to rule (proposed text in the brief's Outcome), not a choice made here.

### 4.3 What every model's registry entry records (S6.4)

`router/live/registry.py`, one entry per model: model id, provider, family, sibling of (if any),
role (`calibration` / `held_out` / `paid_top`), rung, published paid price with source URL and access
date (read through `router/data/prices.py`, the single price source, R7), free-tier quota as read by
the user, `temperature_supported`, the reasoning setting sent, `max_tokens`, and the date range of
the collection. The `model` field each response returns is stored per call, since a provider can
change the weights behind an id without changing the id.

**Request settings (open point P2, rec. (a)).**
(a) The Phase 5 prompt (the task file's `prompt` as one user message, no system prompt);
`temperature` 0.2 where the model accepts it (Phase 5's value), omitted and recorded otherwise;
**`max_tokens` 8192 for every model**; reasoning settings at each provider's default, sent
explicitly where the API takes them (GPT-OSS `reasoning_effort` default, not stated on the page, is
read from the first response and then pinned); Opus 4.6 **without thinking** (on 4.6 thinking is off
unless set). Phase 5's 4,096 cap truncated 13 of 65 Qwen3-32B answers, 11 of them inside
`<think>`, so a reasoning model needs more room; one cap for every model keeps the comparison fair.
**Unconfirmed collision with Groq's TPM.** The Developer-plan figure for all three Groq models is
8K TPM. Neither the rate-limit page nor the errors page says whether a request's `max_tokens` counts
against TPM before generation (read 2026-11-29; the only stated error is 429). If it does, every
request at 8,192 plus ~215 prompt tokens exceeds 8K and is refused, and the free tier may be lower.
So (a) holds only if the console's TPM for each Groq model is at least about 8.5K, or the provider
counts only generated tokens. Otherwise the choice is between:
- **(a′) 4,096 for every model** (one cap, Phase 5's value): fits, but brings back truncation of
  reasoning models (13 of 65 Qwen3-32B answers in Phase 5), reported as `truncated_output`;
- **(a″) a cap per provider** (Groq 4,096 or what TPM allows, Opus and Gemini 8,192): less
  truncation, but the cap differs between models, which DP3's comparison then carries.
The user reads the TPM from the Groq console (§9) and rules among (a), (a′), (a″).
(b) `max_tokens` 4096 as in Phase 5. Comparable to Phase 5, but it truncates reasoning models.
(c) Opus with adaptive thinking. Its outputs grow and the worst-case spend doubles at the same cap.

---

## 5. The spend plan (projection) and the stop rule

### 5.1 Projection from measured token counts

`python -m router.experiments.s6_projection` writes `data/live/s6_spend_projection/` from the 324
Phase 5 rows with a response. **These are projections.** The token counts were measured with each
Phase 5 model's tokenizer; Opus 4.6 uses Anthropic's earlier tokenizer, and no paid-model count
exists until a call is made (token counting is itself an API call, not used here).

Measured (`token_stats.csv`): prompt tokens mean 215, max 341; output tokens mean 755, p90 2,251,
max 4,096. By model, the output mean runs from 251 (Llama-3.3-70B) to 2,352 (Qwen3-32B, a reasoning
model; 13 of its 65 answers hit 4,096).

Worst case per Opus call = 341 input tokens × $5/M + `max_tokens` × $25/M:

| `max_tokens` | Worst case per call | Calls in $20 | Batch (×0.5) per call |
|---|---|---|---|
| 4,096 | $0.1041 | 192 | $0.0521 |
| 8,192 | $0.2065 | 96 | $0.1033 |
| 16,000 | $0.4017 | 49 | $0.2009 |

Paid calls by plan (pilot = 20 tasks × 2 runs = 40 calls; S7.2 = 65 tasks × R runs; with reuse, the
pilot's 2 runs count as S7.2's runs 1–2 on those 20 tasks):

| R in S7.2 | Pilot reused | Opus calls | Worst, 8,192, standard | Worst, 8,192, batch | Worst, 4,096, standard | Projection at measured means (all models / longest model), standard |
|---|---|---|---|---|---|---|
| 2 | yes | 130 | $26.85 | **$13.42** | $13.53 | $2.59 / $7.78 |
| 2 | no | 170 | $35.11 | $17.55 | $17.70 | $3.39 / $10.18 |
| 3 | yes | 195 | $40.27 | $20.13 | $20.30 | $3.89 / $11.67 |
| 3 | no | 235 | $48.53 | $24.26 | $24.46 | $4.69 / $14.07 |

Free models cost $0; their limit is quota, not money. At Phase 5's per-call token use, one run of
65 tasks needs about 65 × (215 + 755) ≈ 63K tokens for a short-output model and about
65 × (193 + 2,352) ≈ 165K for a Qwen-like reasoning model, against Groq's 200K TPD Developer-plan
figure (free-tier figure not confirmed). So a reasoning model's runs may take one day each.

**Open point P3: the spend plan (rec. (a)).**
(a) **Opus through the Batch API, `max_tokens` 8192, R = 2, pilot reused.** Worst case $13.42 for
pilot plus S7.2, within $20 with $6.58 to spare. The pilot alone: 40 calls, worst case **$4.13**.
(b) Standard API, `max_tokens` 4096, R = 2, pilot reused: worst case $13.53, but Opus would be
capped at a different `max_tokens` from the free models, or all models at 4,096 (P2 (b)).
(c) R = 3 needs batch and leaves $0 headroom at 8,192 ($20.13 worst case): not recommended unless
the stop rule is allowed to end S7.2's third run early.

**Approval is per stage.** This checkpoint asks for the pilot only: **$5.00** (the pilot's $4.13
worst case, rounded up). S7.2's amount is asked for after DP3, from the pilot's measured costs.

### 5.2 The stop rule (fixed)

- Before each paid request (or batch submission), the gateway computes
  `committed = spent + Σ worst_case(request)`, where `spent` is the sum of costs already logged
  from returned usage, and `worst_case = bytes(prompt) × input price + max_tokens × output price`.
  The UTF-8 byte count bounds the token count from above for any BPE tokenizer, so no token-count
  call is needed.
- If `committed` exceeds the approved amount for the stage, the request is not sent and the
  collection stops with a logged reason. The same check runs against `LIVE_BUDGET_USD` ($20) over
  all stages.
- A failed paid request with no usage is logged at its worst case until the provider's usage
  report says otherwise.
- The hard cap in the Anthropic console is set by the user (the brief: ask, do not assume) at or
  below the approved amount.
- Tests on a stubbed provider: a request that would cross the amount is not sent; the running total
  equals the sum of logged costs; a batch whose worst case crosses the amount is not submitted.

---

## 6. The pilot (S6.5)

### 6.1 Tasks (open point P4, rec. (a))

(a) **20 tasks, 4 per category** (the 5 categories have 13 tasks each). Per category, sort the task
ids, permute them with `stats.rng(GATE_SEED = 0, "s6_pilot_tasks", category_index)`, stream id
**51**, where `category_index` is the position in the sorted category list, and take the first 4.
The draw is committed (task list and stream registration) before any live call.
(b) A simple random draw of 20 of the 65. A category could get 1 task.

### 6.2 Runs and models

- **2 runs per task** (`DP3_MIN_RUNS_PER_TASK`), every model in the pool (calibration and held out),
  so the pilot's 20 × 5 × 2 cells form a complete block of the S7.2 matrix.
- Each output runs once through the sandbox under the `live` profile (§1.8); the hidden/visible
  split (§3) is applied afterwards. Every response is cached before it is executed (§8).

### 6.3 Overlap with S7.2 (open point P5, rec. (a))

SC5 needs every model × all 65 tasks in S7.2, so the pilot tasks cannot be left out of S7.2. The
choice is whether the pilot's responses are reused.
(a) **Reuse:** the pilot's runs 1–2 are S7.2's runs 1–2 on those 20 tasks; S7.2 collects the other
45 tasks × 2 runs. This saves 40 paid calls (worst case $4.13, §5.1).
- Effect on S7.2/S7.3: the 65-task noise-corrected oracle and false-pass curve include 20 tasks
  whose outcomes were seen at DP3, so the S7.3 gap is not independent of DP3's.
- Effect on C3: none of the pilot results set anything C3 uses (the split, the f grid and the
  acceptance rule are fixed before the pilot), so the reuse cannot tune the curve.
(b) **Fresh runs:** S7.2 collects new runs on all 65 tasks. S7.3 is then independent of DP3, at 40
more paid calls.

### 6.4 "With the frozen procedure" on the live pool (open point P6, rec. (a))

The frozen procedure (`s7_frozen.json`) was selected on CodeRouterBench; its cell predictor and
lookup tables are fitted there and have no live calibration data. O14's routing gap is an oracle
headroom, so DP3 itself needs no router.
(a) **DP3 is computed without a router** (§7). The frozen procedure is replayed on the pilot matrix
as an exploratory transfer check only, with its live tables fitted leave-one-task-out within the
pilot. It is labelled exploratory and gates nothing. The manifest and the files it pins are not
touched.
(b) No frozen-procedure run in S6; the procedure first meets live data in S7.
(c) Fit the procedure's tables on Phase 5. Rejected: four of Phase 5's five models are retired, so
the pools barely overlap.

---

## 7. DP3's decision rule (open point P7, for the user to rule before any pilot number exists)

**Rec. (a), every element below.**

- **Ground truth:** `hidden_pass` (§2.2), the S0.1 live acceptance. An output that did not run counts
  as a fail. The full-suite pass is a sensitivity check.
- **Models:** the calibration pool (§4.2 (a): gpt-oss-120b, qwen3.8-27b, Opus). Held-out models are
  a sensitivity check (all five models). **This narrows CLAIMS' "the live pool (free models plus the
  paid top model)" to two free models**, while SC5 asks for three; the plain reading, all five
  models, is option (e) below.
- **Tasks:** the 20 pilot tasks. A cell still missing after the §8 retries (no response) drops its
  task from every model's count (complete cases); the number dropped is reported.
- **Prices for ties:** the published prices of §4.1 (output, then input, then model id).
- **Best single model `b`:** the highest run-1 acceptance `A_m1 = mean_t y(m, t, 1)`; ties go to the
  cheaper model.
- **Oracle choice:** per task, the cheapest model that passes on run 1; if none passes on run 1,
  `b`. This is the cheap-sufficiency reading: it moves away from `b` on tasks where `b` also passed,
  so a cheaper model's run-2 miss there lowers `G`. The headroom reading is option (f) below.
- **Routing gap:** `G = 100 × (mean_t y(choice_t, t, 2) − A_b2)`, in points. This is O14 as written:
  choose on run 1, score on run 2.
- **Run-to-run SD:** per model `s_m = 100 × |A_m1 − A_m2| / √2` (the SD of its two run-level
  acceptance rates), pooled as `SD = sqrt(mean_m s_m²)` over the calibration pool. With 2 runs and 3
  models this estimate has 3 degrees of freedom; that is stated next to the verdict.
- **Verdict:** **yes if `G > 2 × SD`** (`DP3_GAP_SD_MULTIPLE`), on point estimates, matching how
  the other decision points decide on points and report CIs. If `SD = 0`, the rule reduces to
  `G > 0`, and the report says the SD was measured as 0.
- **Reported with it:** 95% cluster-bootstrap CIs over tasks for `G` and `SD` (`N_BOOT` = 1000,
  `stats.rng(0, "s6_dp3_boot", 0)`, stream id **52**); the reversed direction (choose on run 2,
  score on run 1) and the mean of both directions; the full-suite and all-five-model versions.
  None of these changes the verdict.
- **Label:** "DP3 (S6 pilot): yes / no — 20 tasks, 2 runs, 3 calibration models; pilot scale". S7.3
  reports the same gap on 65 tasks as a characterisation. If it disagrees with the pilot verdict,
  the disagreement is reported; DP3 is not re-decided.

Options for the user on single elements: (b) average both directions as the primary `G`; (c) SD from
`b` alone; (d) decide on the CI lower bound of `G` instead of the point estimate; (e) all five pool
models in the primary count (the plain reading of CLAIMS DP3); (f) the oracle keeps `b` on every
task where `b` passes on run 1, and otherwise takes the cheapest run-1 passer, so `G` measures pure
acceptance headroom over `b`. (a) and (f) measure different things, cheap sufficiency and
headroom; the user picks one before any pilot number exists, and the other is reported.

---

## 8. The cache and the call log (S6.4)

- **Cache key:** SHA-256 of the canonical JSON (sorted keys) of `{provider, model_id, api_version,
  endpoint (messages or batch), messages, max_tokens, temperature (or "omitted"), reasoning and
  thinking settings, prompt_template_version, task_id, run_index}`. **`run_index` is in the key**,
  so run 2 is a new request and never a cache hit of run 1 (without it the run-to-run SD would be 0
  by construction). A key that is present is never requested again.
- **Cache entries:** `data/live/cache/<first 2 hex>/<key>.json`, one file per key, written once:
  the request body (no headers), the provider's response JSON as returned (content, usage, the
  returned `model`, the response or batch id), and `{provider, model_id, date_utc, tokens_in,
  tokens_out, cost_usd}` with cost from `router/data/prices.py`. Never overwritten. Responses carry
  no secret and are committed, so the analysis replays from the repository.
- **Call log:** `data/live/call_log.jsonl`, append-only, one line per attempt (failed ones too):
  UTC time, key, provider, model id, returned model, HTTP status or error class, tokens, cost,
  `spent` and `committed` before the call, the approved amount, and the batch id. It never holds
  headers, keys or connection strings; a test scans the file and the cache for key-like patterns.
- **Retries:** 429 and 5xx are retried with backoff, up to 5 attempts per key; each attempt is a log
  line; a paid retry counts in `spent` (§5.2).
- **Replay:** the analysis reads only the cache. `s6_pilot` builds the model × task × run matrix from
  it, runs every output through the sandbox (`live` profile), writes `outputs.csv`, `tests.csv` and
  `reports.jsonl.gz` under `data/live/s6_pilot/`, and computes DP3 from those files. Spend is fixed
  by the matrix, not by any policy. A re-run of the replay from the same cache gives byte-identical
  analysis files.
- **Stream ids used by S6:** 50 (`s6_test_split`, registered), 51 (`s6_pilot_tasks`) and 52
  (`s6_dp3_boot`), each registered in `stats.STREAM_IDS` in the commit that first uses it.

---

## 9. Before any call: what the user does

1. Rule P1–P7 (§4–§7) and approve the pilot amount (rec. $5.00).
2. Set a hard spend cap in the Anthropic console at or below the approved amount, and say so.
3. Put the keys in `pipeline/.env` (main checkout): `ANTHROPIC_API_KEY` and, for (a),
   `GEMINI_API_KEY` (or the name the registry uses). On 2026-11-29 the file holds only
   `GROQ_API_KEY` of the provider keys (checked by variable name only).
4. Read the free-tier limits from the Groq and Google AI Studio consoles for the chosen models and
   paste them (these were not on the public pages).
5. Confirm the Groq account is on the free plan or the Developer plan (the retirements above apply
   to both; the quotas differ).

---

## 10. Checkpoint 3: the rulings in force and the collection settings

Ruled at the reviewer check of checkpoint 2 (2026-11-30, approved by the user; CLAIMS A10 on `main`
as `806b066`). This section fixes what §4–§8 left open, before any code that uses it and before any
live call.

### 10.1 Rulings
- **P1 (a), under CLAIMS A10.** Calibration: `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` (Groq) and
  `claude-opus-4-6` (Anthropic). Held out: `openai/gpt-oss-20b` (Groq) and `gemini-3.1-flash-lite`
  (Google).
- **P8 (new).** The three Groq models are collected on all 65 tasks × 2 runs in checkpoint 3. The
  45 non-pilot tasks' responses are cached and **sealed**: not executed, not scored and not read by
  any analysis until S7.2. `s6_pilot` reads only the 20 pilot task ids (tested). Gemini and Opus
  collect the 20 pilot tasks only.
- **P2.** One output cap `C` for every model: 8,192 if Groq accepts it, otherwise the largest single
  cap Groq accepts for every model, at least 4,096 (§10.4). Truncated outputs are reported as
  `truncated_output`. Temperature 0.2 where accepted; Opus without thinking.
- **P3 (a).** Opus through the Batch API, R = 2, pilot runs reused in S7.2. **Pilot limit $5.00,
  combined across Anthropic and Gemini.** S7.2's amount is requested after DP3.
- **P4 (a), P5 (a), P6 (a)** as recommended. P6's exploratory replay of the frozen procedure is not
  in the checkpoint 3 go-ahead list; it is left for a later step and gates nothing.
- **P7: (a) with (e) and (f).** Models: all five pool models (primary); the three calibration
  models are a sensitivity check. Oracle: (f) headroom; (a) cheap sufficiency reported beside it.
  The rest as §7 (a).
- **P9 (new), report-only lines beside DP3:** DP3's figures with full-suite pass as ground truth,
  and the number of pilot tasks on which the five models disagree on run 1.
- **Gemini is billed** (the user, 2026-11-30): a paid Tier 1 project with no free tier; standard
  (synchronous) calls; inside the $5.00 combined limit.

### 10.2 Model ids, endpoints and request settings
| Model | Endpoint (raw HTTPS, `httpx`) | Output cap field | Reasoning / thinking sent | Price $/M in / out used for cost |
|---|---|---|---|---|
| `openai/gpt-oss-20b` | Groq `POST /openai/v1/chat/completions` | `max_completion_tokens` | `reasoning_effort: "medium"` | 0.075 / 0.30 (notional, §10.6) |
| `openai/gpt-oss-120b` | same | same | `reasoning_effort: "medium"` | 0.15 / 0.60 (notional) |
| `qwen/qwen3.8-27b` | same | same | pinned from the probe (§10.4) | 0.80 / 4.00 (notional) |
| `gemini-3.1-flash-lite` | Google `POST /v1beta/models/<id>:generateContent` | `generationConfig.maxOutputTokens` | `thinkingConfig.thinkingLevel: "minimal"` | 0.25 / 1.50 |
| `claude-opus-4-6` | Anthropic `POST /v1/messages/batches`, `anthropic-version: 2023-06-01` | `max_tokens` | none (no `thinking` field) | batch 2.50 / 12.50 |

- **Prompt:** the task file's `prompt` as one user message, no system prompt (Phase 5's).
- **Temperature 0.2** on every model. Each provider's page accepts it (Groq range 0–2; Gemini
  3.1 Flash-Lite is not among the models where it is ignored; Opus 4.6 on `2023-06-01`).
  `temperature_sent` is recorded per call.
- **Groq:** `max_tokens` is deprecated in favour of `max_completion_tokens` (API reference, read
  2026-11-30), so the cap goes in that field. GPT-OSS's reasoning comes back in `message.reasoning`
  and counts against the cap. `reasoning_format` is not sent (Qwen's default is `raw`: reasoning in
  `<think>` tags inside the content, stripped by the extractor, §1.4).
- **GPT-OSS `reasoning_effort`:** the API reference states `"medium"` as the default; the reasoning
  page's table lists a value `default` that it says only Qwen supports. `"medium"` is pinned.
- **Qwen `reasoning_effort`:** the pages conflict (the API reference: default `none`; the reasoning
  page's table: `default`). The probe (§10.4) sends none and records whether the response reasons
  (a `<think>` block in the content or reasoning tokens in usage); every later call sends the
  observed value explicitly (`default` if it reasoned, `none` if not).
- **Gemini thinking:** on by default at `minimal` for 3.1 Flash-Lite (thinking page); sent
  explicitly. Thinking tokens are billed at the output price. The page says the output cap includes
  thought tokens for the Interactions API but does not say so for `generateContent`, so each call is
  checked (§10.5).
- **Anthropic client:** raw HTTPS through `httpx` (already installed), not the `anthropic` SDK. The
  SDK is not installed; `pipeline/venv` is shared with the main checkout; and an SDK release that
  sends `2026-10-21` makes `temperature` a 400. The header is fixed in code and asserted by a stubbed
  test on the batch-create request. Same client style for all three providers, so one stub transport
  tests them all.
- **Model ids are checked before any generation request** through each provider's free model
  listing (Groq `GET /openai/v1/models`, Google `GET /v1beta/models/<id>`, Anthropic
  `GET /v1/models/<id>`). A missing id stops the run (the go-ahead's retirement stop). Each
  response's returned `model` (or `modelVersion`) is stored per call.

### 10.3 The pilot draw
§6.1 (a): per category, sort the 13 task ids, permute with `stats.rng(0, "s6_pilot_tasks",
category_index)` (stream id 51, registered in the draw's commit), take the first 4. Written to
`data/live/s6_pilot_tasks.json` and committed before any live call.

### 10.4 The Groq probe (settles P2 and the pacing)
- One probe per Groq model, at `max_completion_tokens` 8,192, with the **longest** of the 65 task
  prompts (BF-009, 1,158 bytes), so a cap that counts against TPM is tested at its worst. No
  `reasoning_effort` on the probe. Probe responses are logged (status, headers, usage, finish
  reason) and not cached; their code is not read or executed.
- The `x-ratelimit-*` headers are recorded in `data/live/s6_groq_probe.json`. Groq documents
  `x-ratelimit-limit-requests` as requests **per day** and `x-ratelimit-limit-tokens` as tokens
  **per minute**; no header gives requests per minute or tokens per day, so those two are recorded
  as not observable from the API (the Developer-plan page figures are 30 RPM and 200K TPD).
- **A size refusal** (an error that names the request as too large for the token limit, HTTP 413 or
  400/429 without `retry-after`) steps the cap down through 7,168, 6,144, 5,120, 4,096 on the
  refusing model; `C` is the largest value every Groq model accepts. A refusal at 4,096 stops the run
  (the go-ahead's stop). **A transient 429** (with `retry-after`) is waited out once and retried.
- `C` is settled before the Opus batch or any Gemini call, and applies to all five models.

### 10.5 The stop rule in practice (§5.2 made concrete)
- One ledger, `data/live/call_log.jsonl`, over Anthropic and Gemini; approved amount **$5.00** for
  the pilot; `LIVE_BUDGET_USD` checked over all stages.
- Worst case per request = UTF-8 bytes of the prompt × input price + `C` × output price, at the
  price path used (batch prices for Opus). The Opus batch commits its 40 requests' worst case at
  submission; each Gemini call adds its own. Before each submission or call:
  `committed = spent + pending worst cases + this request's worst case ≤ $5.00`, else not sent.
  With `C` = 8,192 the pilot's bound is at most $4.72 (Opus 40 × $0.1053, Gemini 40 × $0.0126, at
  the longest prompt).
- **Per-call bound checks:** each returned item's actual cost ≤ its worst case, and for Gemini
  candidates + thoughts tokens ≤ `C`. A failed check stops all paid calls (the bound has broken)
  and is reported.
- Gemini pacing: Tier 1 limits for this model are shown only in the AI Studio console, which the
  session cannot read, so calls start at 5 per minute and back off on 429 (`retry-after` if given,
  else exponential), up to 5 attempts per key. The limits met are recorded.
- The batch is polled (not resubmitted) until it ends; items that error are logged and retried in
  a new batch only if the stop rule allows.
- Whether the Google budget enforces a hard cap or only alerts is not known to the session; the
  session's stop rule is the hard cap. Deviation from S0.9's "hard cap in the provider console",
  logged as such. The Anthropic console cap ($5) is in place (the user).

### 10.6 The Groq collection and the seal
- Order: the 20 pilot tasks × 2 runs × 3 models first, then the 45 sealed tasks. Pacing from the
  probe's headers (`x-ratelimit-remaining-tokens`, `x-ratelimit-reset-tokens`); a 429's
  `retry-after` is honoured. A `retry-after` above 15 minutes (the daily quota) ends that model's
  collection for the session with a logged reason; the collector resumes from the cache.
- The collector prints only key, status, tokens and finish reason, never response text.
- The seal: `data/live/s6_sealed_manifest.json` lists every sealed cache key with the SHA-256 of
  its cache file; `s6_pilot` refuses any task id outside the pilot draw.
- **$0 rests on the Groq account being on the free plan**, which the reviewer section does not
  confirm. Each Groq call's notional cost at the published price is logged next to `cost_usd = 0`.
- Truncation: Groq `finish_reason: "length"`, Anthropic `stop_reason: "max_tokens"`, Gemini
  `finishReason: "MAX_TOKENS"` all map to `truncated_output = true`.

### 10.7 The DP3 computation (pre-registered in code)
`router/live/dp3.py` is committed with tests on synthetic matrices before any pilot output is
executed. Primary: models (e) all five; ground truth `hidden_pass`; `b` = highest run-1 acceptance,
ties to the cheaper model (published output price, then input, then id); oracle (f): `b` where `b`
passes on run 1, else the cheapest run-1 passer, else `b`; `G = 100 × (mean_t y(choice_t, t, 2) −
A_b2)`; `s_m = 100 × |A_m1 − A_m2| / √2`, `SD = sqrt(mean_m s_m²)`; **yes if `G > 2 × SD`**. A task
missing any cell is dropped from every model (complete cases), and the count is reported. CIs: 95%
cluster bootstrap over tasks, `N_BOOT` = 1000, `stats.rng(0, "s6_dp3_boot", 0)` (stream 52,
registered in that commit), the whole computation re-run in each resample. Reported beside it, none
changing the verdict: the reversed direction and the mean of both; oracle (a); the three
calibration models; P9's full-suite ground truth (`full_pass`); P9's run-1 disagreement count (tasks
where the five models' run-1 `hidden_pass` values are not all equal). Label: "DP3 (S6 pilot): yes /
no — 20 tasks, 2 runs, 5 models; pilot scale".


### 10.8 Observed during collection (2026-11-30)
- **Groq checks its tokens-per-minute limit on tokens used, not on the cap:** the probe's requests
  at 8,192 plus a 341-token prompt were accepted under an 8,000 TPM header. `C` = 8,192 for all five
  models. The collector paces on the previous call's tokens.
- **Qwen's reasoning:** the probe without `reasoning_effort` returned no reasoning (no `<think>`, no
  reasoning tokens), so the rule pinned `reasoning_effort: "none"` for Qwen. Qwen runs in its
  non-thinking mode in this collection.
- **A free-plan limit on Qwen's output tokens per minute (OTPM) of 1,000**, seen only in error text,
  not in any header. Groq refuses a request whose *expected* output (its own estimate, which moved
  between requests: "Requested 906", then "Requested 1225") exceeds 1,000, with a 429 and no
  `retry-after`. The same request retried after a minute at the same cap was accepted, so the
  refusal is transient and not a refusal of the cap. Handling (added after the first refusal, before
  any pilot output was executed): wait 65 s and retry, at most 3 tries per cell; a cell still
  refused is logged `cell_missing` and left out. Missing Qwen cells would not be missing at random
  (Groq refuses requests it expects to be long); their number and the tasks DP3's complete-case rule
  drops are reported.
- **The Groq account is on the free plan:** the error text says "Upgrade to Dev Tier". This settles
  §10.6's caveat: Groq's $0 is the free plan.
- **The sealed collection finished in the session:** all three Groq models on the 45 non-pilot tasks
  x 2 runs (270 entries in `data/live/s6_sealed_manifest.json`). Two Qwen cells were refused three
  times each and logged `cell_missing`; a second pass collected both.
- **Account ids are redacted:** provider error text names the Groq organisation id; the call log
  writes `org_<redacted>` in its place (the first error lines were rewritten after every collector
  had stopped, with a backup and an unchanged line count), and a test scans the cache and the stored
  files for the pattern.

---

## Change log

- **2026-11-29, before any ruling, before the code commit.** §1.2 (a): the base is reached through
  a local tag checked against the full id, plus a layer-lineage check, because BuildKit tried a
  registry pull for `FROM sha256:<id>`. §1.4: the "Only reasoning, no answer" case. §2.2: a run
  that times out after a complete report keeps the reported states (`did_not_exit`). Found while
  building the S6.1 code; no model output had been run.
- **2026-11-29, after the S6.6 re-run, before any ruling.** Three additions, each labelled where it
  is stored:
  - **A diagnostic collection, `s6_diag_long_timeout`.** The 8 outputs whose run hit the 120 s limit
    with no report (CSS-012 ×5, CSS-013 ×3) are re-run once with a 600 s limit. The question is
    what they collect given time (§2.5, the API-013/CSS-012 question). It is not a result
    collection and does not replace any row of `s6_rerun_*`.
  - **One more RQ1 row:** `drop_artifactual_except_defective_task`, which is `drop_artifactual`
    without the `defective_task` label, so API-013 and CSS-012 stay in. It answers §4a's
    question of whether `drop_artifactual` should still drop them.
  - **Timing caveat.** The collection logs' `elapsed_s` (container clock) and the UTC timestamps
    (host wall clock) include time the host spent asleep. `container_s` (host monotonic clock)
    does not. Three rows show `elapsed_s` of 200–250 s against a `container_s` of about 120 s.
    Time-limit findings use `container_s` and the time-out flags.
- **Not stored (deviation).** The raw reporter JSON of each run was not kept: only the per-test
  states (`tests.csv`), the run-level row and the log's tails and failure messages. So `tests.csv`
  cannot be rebuilt from a stored report; one output's per-test result is recomputed by running
  it again in the sandbox. Proposed: from checkpoint 3 on, store each run's report (compressed)
  next to the cache.
- **2026-11-30, the checkpoint 1 rulings, before any code that uses them.** S1 ruled (a) plus the
  live-run settings, written as the new §1.8: Jest `--forceExit`, a Playwright per-test timeout
  set by a rule fixed here before the timing run, and a 65/65 reference rerun under those settings.
  S2 ruled (a), with the base's image id and 16 layers recorded in §1.2. S3 (a) and S4 (a) ruled as
  built, so the manifest (`1b402381…`) stands unchanged. §2.2: `visible_pass` is written as one field
  per nominal f, and a level with no visible test is empty, not true; the existing collections get
  the split fields by a rebuild from `tests.csv`. The raw reports are stored from the two §1.8 runs
  on (the ruling said from checkpoint 3). The accepted deviations stand as labelled above.
- **2026-11-30, checkpoint 2, before any live call.** §4–§9 added. The provider pages read on
  2026-11-29 show that four of Phase 5's five Groq models were shut down for free and developer
  accounts in July–August 2026, that no free code-specialised model could be confirmed, and that
  the free-tier quotas are not on the public pages. P1 therefore proposes a CLAIMS S0.9 change (no
  code-specialised model) for the reviewer and user to rule. Stream ids 51 and 52 are reserved here
  and registered in the commits that first use them.
- **2026-11-30, checkpoint 2 (deviation, labelled).** `router/experiments/s6_projection.py` and its
  output files were written and run before §5 was committed; they went in with §5 in one commit. The
  projection is arithmetic on Phase 5's stored token counts and calls nothing. Also added after a
  review pass and before the stop: P1's misses now include the S0.9 tier table; P2 states the
  unconfirmed collision of `max_tokens` 8192 with Groq's 8K TPM and the fallbacks; §4.1 says Opus's
  `temperature` is decided per call path; §7 adds options (e) all five models and (f) the headroom
  tie-break.
- **2026-11-30, checkpoint 3, before any code or live call.** The reviewer's checkpoint 2 rulings
  recorded as §10: P1 (a) under CLAIMS A10; P8 (the Groq models on all 65 tasks, 45 sealed); P2
  (one cap, 8,192 or the largest Groq accepts, at least 4,096); P3 (a) with a $5.00 pilot limit
  combined across Anthropic and Gemini; P4–P6 (a); P7 (a) with (e) all five models and (f) the
  headroom oracle; P9 (two report-only lines); Gemini billed at Tier 1. Settings fixed from the
  provider pages read 2026-11-30: Groq's cap field is `max_completion_tokens`; Groq's rate-limit
  headers give requests per day and tokens per minute only; the two Qwen `reasoning_effort`
  defaults conflict and the probe pins the observed one; GPT-OSS pinned at `medium`; Gemini
  thinking pinned at `minimal` with a per-call bound check; the Anthropic path is raw HTTPS with
  `anthropic-version: 2023-06-01` (no SDK installed). P6's exploratory replay is not in the
  go-ahead list and is left for later. The Google budget's hard-cap status is unknown; the
  session's stop rule is the hard cap (deviation from S0.9's console cap, labelled).
- **2026-11-30, checkpoint 3, during collection (after the rulings; written before any pilot output
  was executed, committed in `e641e8c` after scoring had started; nothing in it depends on a pilot
  result).** §10.8 added: Groq's TPM check counts used tokens (cap 8,192 kept); Qwen pinned at
  `reasoning_effort: "none"` by the probe rule; Qwen's free-plan OTPM limit of 1,000 on Groq's
  estimate of expected output, transient, handled by a bounded retry (65 s, 3 tries, then
  `cell_missing`); the free plan confirmed; organisation ids redacted in the call log. The reason
  for the change is the undocumented OTPM refusal met during collection; no ruled setting changed.
