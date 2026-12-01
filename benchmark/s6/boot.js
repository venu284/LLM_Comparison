// S6 sandbox boot program (docs/research/S6_spec.md §1.3). Runs inside the container only.
//
// Reads {"task_id", "target", "code", "timeout_s"[, "profile", "pw_timeout_ms"]} as JSON on stdin.
// `profile` is "p5" (the default: the S6.6 settings) or "live" (spec §1.8: Jest --forceExit and a
// Playwright per-test timeout of pw_timeout_ms). Writes `code` to `target`
// (the path Phase 5 used, on a tmpfs), runs the task's test file with a JSON reporter, and prints
// one line: "@@S6RESULT@@" + JSON {test_file, runner, exit_code, signal, timed_out, elapsed_s,
// report, stdout_tail, stderr_tail}. The test file is chosen as scripts/run-task.sh chooses it.
'use strict';
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const ROOT = '/benchmark';
const REPORT = '/tmp/report.json';
const TAIL = 8000;

function chooseTest(taskId) {
  const prefix = taskId.split('-')[0];
  const dirs = { FE: 'frontend', API: 'api', CSS: 'css', TS: 'typescript', BF: 'bugfix' };
  const dir = dirs[prefix];
  if (!dir) throw new Error(`unsupported task id: ${taskId}`);
  if (prefix === 'CSS' && fs.existsSync(path.join(ROOT, `tests/css/${taskId}.spec.js`))) {
    return { file: `tests/css/${taskId}.spec.js`, runner: 'playwright' };
  }
  const exts = { FE: ['jsx'], API: ['js'], CSS: ['js'], TS: ['ts'], BF: ['js', 'jsx', 'ts', 'tsx'] }[prefix];
  for (const ext of exts) {
    const file = `tests/${dir}/${taskId}.test.${ext}`;
    if (fs.existsSync(path.join(ROOT, file))) return { file, runner: 'jest' };
  }
  throw new Error(`no test file for ${taskId}`);
}

// The runner and its arguments for one task under one settings profile (spec §1.3, §1.8).
function buildArgs(test, profile, pwTimeoutMs) {
  profile = profile || 'p5';
  if (profile !== 'p5' && profile !== 'live') throw new Error(`unknown profile: ${profile}`);
  if (test.runner === 'jest') {
    const args = [test.file, '--runInBand', '--ci', '--json', `--outputFile=${REPORT}`,
      '--cacheDirectory=/tmp/jest-cache', '--watchman=false'];
    if (profile === 'live') args.push('--forceExit');
    return { cmd: path.join(ROOT, 'node_modules/.bin/jest'), args };
  }
  const args = ['test', test.file, '--reporter=json', '--output=/tmp/pw-output', '--workers=1'];
  if (profile === 'live') {
    if (!Number.isInteger(pwTimeoutMs) || pwTimeoutMs < 10000) {
      throw new Error(`live profile needs pw_timeout_ms >= 10000, got ${pwTimeoutMs}`);
    }
    args.push(`--timeout=${pwTimeoutMs}`);
  }
  return { cmd: path.join(ROOT, 'node_modules/.bin/playwright'), args };
}

function main() {
  const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
  const target = path.resolve(ROOT, payload.target);
  if (!target.startsWith(path.join(ROOT, 'solutions') + path.sep)) {
    throw new Error(`target outside solutions/: ${payload.target}`);
  }
  fs.writeFileSync(target, payload.code, 'utf8');
  const test = chooseTest(payload.task_id);
  const { cmd, args } = buildArgs(test, payload.profile, payload.pw_timeout_ms);
  const env = Object.assign({}, process.env, { PLAYWRIGHT_JSON_OUTPUT_NAME: REPORT });
  const t0 = Date.now();
  const r = spawnSync(cmd, args, {
    cwd: ROOT, env, encoding: 'utf8', timeout: payload.timeout_s * 1000,
    killSignal: 'SIGKILL', maxBuffer: 64 * 1024 * 1024,
  });
  const elapsed = (Date.now() - t0) / 1000;
  let report = null;
  if (fs.existsSync(REPORT)) {
    try { report = JSON.parse(fs.readFileSync(REPORT, 'utf8')); } catch (e) { report = null; }
  }
  const timedOut = !!(r.error && r.error.code === 'ETIMEDOUT');
  const out = {
    test_file: test.file,
    runner: test.runner,
    profile: payload.profile || 'p5',
    args,
    exit_code: r.status,
    signal: r.signal,
    timed_out: timedOut,
    spawn_error: r.error && !timedOut ? String(r.error) : null,
    elapsed_s: Math.round(elapsed * 1000) / 1000,
    report,
    stdout_tail: (r.stdout || '').slice(-TAIL),
    stderr_tail: (r.stderr || '').slice(-TAIL),
  };
  process.stdout.write('@@S6RESULT@@' + JSON.stringify(out) + '\n');
}

if (require.main === module) {
  try {
    main();
  } catch (e) {
    process.stdout.write('@@S6RESULT@@' + JSON.stringify({ boot_error: String(e && e.stack || e) }) + '\n');
  }
}

module.exports = { buildArgs, chooseTest };
