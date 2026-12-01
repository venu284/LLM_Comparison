"""S6.1 fixes to the reused pipeline components (docs/research/S6_spec.md §1.4–§1.7). No Docker and
no network: subprocess and LiteLLM are stubbed."""

from __future__ import annotations

import asyncio
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_eval
from components.code_extractor import CodeExtractor, strip_think
from components.llm_gateway import LLMGateway, LLMResponse
from components.test_runner import TestRunner
from config import ModelConfig
from router.live import sandbox

CODE = "```javascript\nconst express = require('express');\nmodule.exports = express();\n```"


class ThinkStrippingTests(unittest.TestCase):
    def test_closed_block_is_removed(self):
        out, stripped, unterminated = strip_think("<think>\nplan ```js\nbad()\n```\n</think>\n" + CODE)
        self.assertEqual(out.strip(), CODE)
        self.assertTrue(stripped)
        self.assertFalse(unterminated)

    def test_two_blocks_and_case(self):
        out, stripped, _ = strip_think("<THINK>a</THINK>x<think>b</think>y")
        self.assertEqual(out, "xy")
        self.assertTrue(stripped)

    def test_unterminated_block_drops_the_rest(self):
        out, stripped, unterminated = strip_think("intro <think>reasoning that never ends ```js\nx\n```")
        self.assertEqual(out, "intro ")
        self.assertTrue(stripped and unterminated)

    def test_no_block_is_unchanged(self):
        self.assertEqual(strip_think(CODE), (CODE, False, False))

    def test_extractor_uses_the_code_after_the_block(self):
        with TemporaryDirectory() as d:
            ex = CodeExtractor(temp_dir=Path(d))
            res = ex.extract("<think>```js\nwrong()\n```</think>\n" + CODE, "API-001", "Qwen3-32B", ".js")
            self.assertTrue(res.success and res.think_stripped)
            self.assertNotIn("wrong()", res.code)
            p5 = CodeExtractor(temp_dir=Path(d), strip_think=False).extract(
                "<think>```js\nwrong()\n```</think>\n" + CODE, "API-001", "Qwen3-32B", ".js")
            self.assertFalse(p5.think_stripped)

    def test_unterminated_only_reasoning_fails_extraction(self):
        with TemporaryDirectory() as d:
            res = CodeExtractor(temp_dir=Path(d)).extract("<think>still thinking", "API-001", "m", ".js")
            self.assertFalse(res.success)
            self.assertEqual(res.failure_reason, "unterminated <think>")


class TempFileTests(unittest.TestCase):
    def test_each_attempt_has_its_own_file_and_cleanup_is_scoped(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "unrelated.txt").write_text("keep me")
            a, b = CodeExtractor(temp_dir=root), CodeExtractor(temp_dir=root)
            fa1 = a.extract(CODE, "API-001", "m", ".js").file_path
            fa2 = a.extract(CODE, "API-001", "m", ".js").file_path
            fb = b.extract(CODE, "API-001", "m", ".js").file_path
            self.assertEqual(len({fa1, fa2, fb}), 3)
            a.cleanup()
            self.assertFalse(Path(fa1).exists() or Path(fa2).exists())
            self.assertTrue(Path(fb).exists())
            self.assertTrue((root / "unrelated.txt").exists())
            b.cleanup()


def _fake_docker(result, calls, delay_run=None):
    tag = sandbox.image_tag()

    def run(args, **kw):
        calls.append(list(args))
        if args[:2] == ["docker", "info"]:
            return subprocess.CompletedProcess(args, 0, "29", "")
        if args[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(args, 0, "sha256:x", "")
        if args[:2] == ["docker", "run"]:
            if result == "timeout":
                raise subprocess.TimeoutExpired(args, kw["timeout"])
            return subprocess.CompletedProcess(args, 0, sandbox.RESULT_MARK + json.dumps(result) + "\n", "")
        if args[:2] == ["docker", "kill"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)
    return run, tag


REPORT = {"runner": "jest", "exit_code": 1, "timed_out": False, "elapsed_s": 1.5,
          "report": {"testResults": [{"assertionResults": [
              {"ancestorTitles": ["S"], "title": "a", "status": "passed"},
              {"ancestorTitles": ["S"], "title": "b", "status": "failed"}]}]}}


class TestRunnerTests(unittest.TestCase):
    def _candidate(self, d):
        p = Path(d) / "c.js"
        p.write_text("module.exports = 1")
        return str(p)

    def test_model_name_ids_and_true_count(self):
        calls = []
        run, tag = _fake_docker(REPORT, calls)
        with TemporaryDirectory() as d:
            r = TestRunner(run=run).run("API-001", "api", self._candidate(d), ".js", model_name="Qwen3-32B")
        self.assertEqual(r.model_name, "Qwen3-32B")
        self.assertEqual(r.tests_total, 2)
        self.assertEqual(r.tests_passed, 1)
        self.assertEqual([a.name for a in r.assertions], ["API-001::S › a", "API-001::S › b"])
        self.assertEqual(r.failure_mode, "tests_failed")
        self.assertEqual(r.image_tag, tag)

    def test_image_is_ensured_before_the_container_starts(self):
        calls = []
        run, _ = _fake_docker(REPORT, calls)
        with TemporaryDirectory() as d:
            TestRunner(run=run).run("API-001", "api", self._candidate(d), ".js")
        first_run = next(i for i, c in enumerate(calls) if c[:2] == ["docker", "run"])
        self.assertTrue(any(c[:3] == ["docker", "image", "inspect"] for c in calls[:first_run]))

    def test_named_container_is_killed_on_timeout(self):
        calls = []
        run, _ = _fake_docker("timeout", calls)
        with TemporaryDirectory() as d:
            r = TestRunner(run=run).run("API-001", "api", self._candidate(d), ".js")
        start = next(c for c in calls if c[:2] == ["docker", "run"])
        name = start[start.index("--name") + 1]
        self.assertIn(["docker", "kill", name], calls)
        self.assertEqual((r.failure_mode, r.tests_total, r.overall_pass), ("timeout", 0, False))
        self.assertTrue(r.timed_out)

    def test_run_async_matches_run(self):
        calls = []
        run, _ = _fake_docker(REPORT, calls)
        with TemporaryDirectory() as d:
            c = self._candidate(d)
            tr = TestRunner(run=run)
            a = tr.run("API-001", "api", c, ".js", model_name="m")
            b = asyncio.run(tr.run_async("API-001", "api", c, ".js", model_name="m"))
        self.assertEqual((a.tests_total, a.tests_passed, a.failure_mode, [x.name for x in a.assertions]),
                         (b.tests_total, b.tests_passed, b.failure_mode, [x.name for x in b.assertions]))


class TemperatureTests(unittest.TestCase):
    def _call(self, model):
        seen = {}

        class Msg:
            content = "ok"

        class Choice:
            message = Msg()

        class Resp:
            choices = [Choice()]
            usage = {"prompt_tokens": 1, "completion_tokens": 1}

        async def fake(**kw):
            seen.update(kw)
            return Resp()

        with patch("components.llm_gateway.litellm.acompletion", fake), \
                patch.dict("os.environ", {model.api_key_env: "test-not-a-key"}):
            r = asyncio.run(LLMGateway(models=[model], temperature=0.2).query_single("p", model))
        return seen, r

    def test_temperature_omitted_for_unsupported_model(self):
        m = ModelConfig("Opus", "anthropic/claude-opus-4-6", "anthropic", "S6_TEST_KEY_A", temperature_supported=False)
        seen, r = self._call(m)
        self.assertNotIn("temperature", seen)
        self.assertIsNone(r.temperature_sent)

    def test_temperature_sent_by_default(self):
        m = ModelConfig("Groq", "groq/x", "groq", "S6_TEST_KEY_B")
        seen, r = self._call(m)
        self.assertEqual(seen["temperature"], 0.2)
        self.assertEqual(r.temperature_sent, 0.2)


class FailureBuilderTests(unittest.TestCase):
    def _resp(self, raw=""):
        return LLMResponse("m", "x/m", raw, None, 1, 1, 0, raw != "", None if raw else "boom")

    def test_llm_failure_records_zero_tests(self):
        r = run_eval._build_failed_run_result("FE-001", 1, self._resp(), tests_total=9)
        self.assertEqual((r.tests_total, r.failure_mode), (0, "llm_error"))

    def test_extraction_failure_records_zero_tests(self):
        from components.code_extractor import ExtractionResult
        ex = ExtractionResult(False, "", None, "none", "No extractable code found")
        r = run_eval._build_extraction_failure_result("FE-001", 1, self._resp("text"), ex, tests_total=9)
        self.assertEqual((r.tests_total, r.failure_mode), (0, "extraction_failed"))
        ex = ExtractionResult(False, "", None, "none", "Empty response")
        r = run_eval._build_extraction_failure_result("FE-001", 1, self._resp(" "), ex, tests_total=9)
        self.assertEqual(r.failure_mode, "empty_response")


if __name__ == "__main__":
    unittest.main()
