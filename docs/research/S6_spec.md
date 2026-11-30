# S6 spec: the live pilot (pre-registration)

_Written 2026-11-29 on branch `s6-live` (from `main` at `a9e8530`), before any S6 code or run.
Brief: `.claude/handover/2026-11-30-s6-live-pilot.md`. Status: **§1–§3 ruled at the checkpoint 1
review (2026-11-30: S1, S2 (a), S3 (a), S4 (a)); §1.8 (the live-run settings) added after that
ruling. §4–§8 (checkpoint 2) are added in later commits.** Each section is committed before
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
**(fixed)** with their source. Sections §4–§8 (live pool, spend plan, pilot, DP3's rule, cache and
call log) are written at checkpoint 2.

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
