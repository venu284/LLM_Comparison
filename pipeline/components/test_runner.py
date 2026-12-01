from __future__ import annotations

import asyncio
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from config import BENCHMARK_DIR, REPO_ROOT, get_experiment_settings

logger = logging.getLogger(__name__)

# router/ lives at the repo root; pipeline scripts run from pipeline/, so make it importable.
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))


@dataclass
class TestAssertion:
    name: str
    passed: bool
    error_message: Optional[str] = None
    state: str = ""          # S6 states: passed, failed, skipped, error


@dataclass
class TestResult:
    task_id: str
    model_name: str
    overall_pass: bool
    tests_passed: int
    tests_total: int         # the true collected count (0 when nothing ran)
    assertions: List[TestAssertion] = field(default_factory=list)
    execution_time_ms: int = 0
    runner_error: Optional[str] = None
    eslint_warnings: int = 0
    ts_any_count: int = 0
    compiler_errors: int = 0
    failure_mode: Optional[str] = None
    timed_out: bool = False
    image_tag: Optional[str] = None
    sandbox: Optional[dict] = field(default=None, repr=False)


class TestRunner:
    """Runs one candidate file against its task's tests in the S6 sandbox (S6 spec §1.1, §1.5).

    Every run goes through `router.live.sandbox`: no network, non-root, read-only root, limits, a
    named container that is killed on the host wall limit. The image is ensured once, before any
    timing starts. Results come from the Jest or Playwright JSON reporter with stable test ids;
    the old text parser is kept only as `legacy_parse` for comparisons with Phase 5.
    """

    __test__ = False   # not a pytest test class

    def __init__(self, benchmark_dir: Path = BENCHMARK_DIR, limits=None,
                 run: Optional[Callable] = None):
        from router.live import sandbox

        self._sandbox = sandbox
        self.benchmark_dir = benchmark_dir
        self.docker_script = benchmark_dir / "docker-run.sh"
        self.limits = limits or sandbox.Limits()
        self.timeout_seconds = self.limits.timeout_s
        self._run = run
        self._image: Optional[str] = None

    def ensure_image(self) -> str:
        if self._image is None:
            kwargs = {"run": self._run} if self._run else {}
            self._image = self._sandbox.ensure_image(self.benchmark_dir, **kwargs)
        return self._image

    def run(
        self,
        task_id: str,
        category: str,
        code_file_path: str,
        expected_extension: str,
        model_name: str = "unknown",
    ) -> TestResult:
        from router.live import results

        image = self.ensure_image()          # before the clock starts
        try:
            code = Path(code_file_path).read_text(encoding="utf-8")
        except OSError as exc:
            return TestResult(task_id=task_id, model_name=model_name, overall_pass=False,
                              tests_passed=0, tests_total=0, runner_error=f"cannot read candidate: {exc}",
                              failure_mode="runner_error")
        kwargs = {"run": self._run} if self._run else {}
        res = self._sandbox.run_code(task_id, code, image=image, limits=self.limits,
                                     benchmark_dir=self.benchmark_dir, **kwargs)
        collected = results.tests_from_result(res)
        ids = [results.test_id(task_id, path) for path, _ in collected]
        graded = results.grade(task_id, res, ids)
        failure_mode, runner_error = results.classify(res, graded)
        assertions = [TestAssertion(name=tid, passed=(state == "passed"), state=state)
                      for tid, state in zip(ids, (st for _, st in collected))]
        passed = sum(a.passed for a in assertions)
        return TestResult(
            task_id=task_id,
            model_name=model_name,
            overall_pass=failure_mode == "passed",
            tests_passed=passed,
            tests_total=len(assertions),
            assertions=assertions,
            execution_time_ms=int(float(res.get("elapsed_s") or 0) * 1000),
            runner_error=runner_error,
            ts_any_count=self._count_any_usage(category, code_file_path),
            compiler_errors=len(re.findall(r"\berror TS\d+:", (res.get("stdout_tail") or "") + (res.get("stderr_tail") or ""))),
            failure_mode=failure_mode,
            timed_out=bool(res.get("timed_out") or res.get("host_timeout")),
            image_tag=image,
            sandbox=res,
        )

    async def run_async(self, *args, **kwargs) -> TestResult:
        """`run` off the event loop, so a 2-minute test run does not block other coroutines."""
        return await asyncio.to_thread(self.run, *args, **kwargs)

    def legacy_parse(
        self,
        task_id: str,
        category: str,
        code_file_path: str,
        stdout: str,
        stderr: str,
        returncode: int,
    ) -> TestResult:
        """Phase 5's text parser, kept for comparisons only. It decides no new result."""
        return self._parse_output(task_id, category, code_file_path, stdout, stderr, returncode)

    def _parse_output(
        self,
        task_id: str,
        category: str,
        code_file_path: str,
        stdout: str,
        stderr: str,
        returncode: int,
    ) -> TestResult:
        combined = (stdout or "") + ("\n" + stderr if stderr else "")
        tests_passed, tests_failed, tests_total = self._parse_test_counts(combined)
        execution_time_ms = self._parse_execution_time_ms(combined)
        compiler_errors = len(re.findall(r"\berror TS\d+:", combined))
        ts_any_count = self._count_any_usage(category, code_file_path)
        assertions = self._parse_assertions(combined, tests_passed, tests_failed, tests_total)

        runner_error = None
        if returncode != 0 and tests_total == 0:
            runner_error = (stderr or stdout).strip() or "Docker runner failed"

        return TestResult(
            task_id=task_id,
            model_name="unknown",
            overall_pass=(returncode == 0 and tests_failed == 0 and tests_total > 0),
            tests_passed=tests_passed,
            tests_total=tests_total,
            assertions=assertions,
            execution_time_ms=execution_time_ms,
            runner_error=runner_error,
            eslint_warnings=0,
            ts_any_count=ts_any_count,
            compiler_errors=compiler_errors,
        )

    def _parse_test_counts(self, output: str) -> Tuple[int, int, int]:
        tests_line = re.search(r"Tests:\s+([^\n]+)", output)
        if tests_line:
            line = tests_line.group(1)
            passed = int(re.search(r"(\d+)\s+passed", line).group(1)) if re.search(r"(\d+)\s+passed", line) else 0
            failed = int(re.search(r"(\d+)\s+failed", line).group(1)) if re.search(r"(\d+)\s+failed", line) else 0
            total = int(re.search(r"(\d+)\s+total", line).group(1)) if re.search(r"(\d+)\s+total", line) else passed + failed
            return passed, failed, total

        passed_matches = re.findall(r"^\s*(\d+)\s+passed(?:\s+\(|$)", output, re.MULTILINE)
        failed_matches = re.findall(r"^\s*(\d+)\s+failed(?:\s+\(|$)", output, re.MULTILINE)
        total = 0
        if passed_matches or failed_matches:
            passed = int(passed_matches[-1]) if passed_matches else 0
            failed = int(failed_matches[-1]) if failed_matches else 0
            total = passed + failed
            return passed, failed, total

        return 0, 0, 0

    def _parse_execution_time_ms(self, output: str) -> int:
        match = re.search(r"Time:\s+([\d.]+)\s*s", output)
        if match:
            return int(float(match.group(1)) * 1000)

        matches = re.findall(r"\(([\d.]+)s\)", output)
        if matches:
            return int(float(matches[-1]) * 1000)

        return 0

    def _parse_assertions(
        self, output: str, tests_passed: int, tests_failed: int, tests_total: int
    ) -> List[TestAssertion]:
        assertions: List[TestAssertion] = []
        for line in output.splitlines():
            stripped = line.strip()
            pass_match = re.match(r"^[✓✔]\s+(.*)$", stripped)
            fail_match = re.match(r"^[✕x]\s+(.*)$", stripped)
            playwright_fail = re.match(r"^\d+\)\s+.*?›\s+(.*)$", stripped)

            if pass_match:
                assertions.append(TestAssertion(name=pass_match.group(1), passed=True))
            elif fail_match:
                assertions.append(TestAssertion(name=fail_match.group(1), passed=False))
            elif playwright_fail:
                assertions.append(TestAssertion(name=playwright_fail.group(1), passed=False))

        if len(assertions) >= tests_total > 0:
            return assertions[:tests_total]

        remaining_passed = max(0, tests_passed - sum(1 for item in assertions if item.passed))
        remaining_failed = max(0, tests_failed - sum(1 for item in assertions if not item.passed))

        for index in range(remaining_passed):
            assertions.append(TestAssertion(name=f"passed_{index + 1}", passed=True))
        for index in range(remaining_failed):
            assertions.append(TestAssertion(name=f"failed_{index + 1}", passed=False))

        return assertions

    def _count_any_usage(self, category: str, code_file_path: str) -> int:
        if category != "typescript":
            return 0

        try:
            with open(code_file_path, "r", encoding="utf-8") as handle:
                code = handle.read()
        except OSError:
            return 0

        return len(re.findall(r"\bany\b", code))
