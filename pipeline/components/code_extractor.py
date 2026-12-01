from __future__ import annotations

import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from config import ensure_runtime_dirs

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    success: bool
    code: str
    file_path: Optional[str]
    method: str
    failure_reason: Optional[str]
    think_stripped: bool = False


THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)


def strip_think(text: str) -> Tuple[str, bool, bool]:
    """Remove reasoning blocks before extraction (S6 spec §1.4).

    Every closed `<think>...</think>` block is removed. An opening `<think>` with no closing tag
    means the answer was cut off inside its reasoning, so everything from that tag on is removed.
    Returns (text, stripped, unterminated)."""
    out, n = THINK_BLOCK.subn("", text)
    stripped = n > 0
    unterminated = False
    match = THINK_OPEN.search(out)
    if match:
        out = out[: match.start()]
        stripped = unterminated = True
    return out, stripped, unterminated


class CodeExtractor:
    FENCE_PATTERN = re.compile(
        r"```(?:jsx?|tsx?|typescript|javascript|css|html|react)?\s*\n(.*?)\n```",
        re.DOTALL | re.IGNORECASE,
    )
    GENERIC_FENCE = re.compile(r"```\w*\s*\n(.*?)\n```", re.DOTALL)

    def __init__(self, temp_dir: Optional[Path] = None, strip_think: bool = True):
        self.temp_dir = temp_dir or ensure_runtime_dirs()["temp_dir"]
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        # `strip_think=False` reproduces the Phase 5 extractor (the S6.6 re-run's first variant).
        self.strip_think = strip_think
        self._attempt_dir: Optional[Path] = None
        self._counter = 0

    def _own_dir(self) -> Path:
        """This instance's private directory; each attempt writes its own file inside it."""
        if self._attempt_dir is None or not self._attempt_dir.exists():
            self._attempt_dir = Path(tempfile.mkdtemp(prefix="extract-", dir=self.temp_dir))
        return self._attempt_dir

    def extract(
        self,
        raw_response: str,
        task_id: str,
        model_name: str,
        expected_extension: str = ".js",
    ) -> ExtractionResult:
        if not raw_response or not raw_response.strip():
            return ExtractionResult(
                success=False,
                code="",
                file_path=None,
                method="none",
                failure_reason="Empty response",
            )

        think_stripped = False
        if self.strip_think:
            raw_response, think_stripped, unterminated = strip_think(raw_response)
            if not raw_response.strip():
                return ExtractionResult(
                    success=False,
                    code="",
                    file_path=None,
                    method="none",
                    failure_reason="unterminated <think>" if unterminated else "Only reasoning, no answer",
                    think_stripped=think_stripped,
                )

        code, method = self._extract_fenced(raw_response)
        if not code:
            code, method = self._extract_raw(raw_response, expected_extension)
        if not code:
            code, method = self._extract_stripped(raw_response)

        if not code or not code.strip():
            return ExtractionResult(
                success=False,
                code="",
                file_path=None,
                method=method,
                failure_reason="No extractable code found",
                think_stripped=think_stripped,
            )

        validation_error = self._validate(code, expected_extension)
        if validation_error:
            logger.warning(
                "Extracted code has issues for %s/%s: %s",
                task_id,
                model_name,
                validation_error,
            )

        safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
        self._counter += 1
        filepath = self._own_dir() / f"{task_id}_{safe_model}_{self._counter}{expected_extension}"
        with open(filepath, "w", encoding="utf-8") as handle:
            handle.write(code)

        return ExtractionResult(
            success=True,
            code=code,
            file_path=str(filepath),
            method=method,
            failure_reason=None,
            think_stripped=think_stripped,
        )

    def _extract_fenced(self, response: str) -> Tuple[Optional[str], str]:
        matches = self.FENCE_PATTERN.findall(response)
        if matches:
            return max(matches, key=len).strip(), "fenced_specific"

        matches = self.GENERIC_FENCE.findall(response)
        if matches:
            return max(matches, key=len).strip(), "fenced_generic"

        return None, "no_fences"

    def _extract_raw(self, response: str, extension: str) -> Tuple[Optional[str], str]:
        indicators = {
            ".jsx": ["import ", "export ", "function ", "const ", "return ("],
            ".js": ["const ", "module.exports", "require(", "function ", "app."],
            ".ts": ["interface ", "type ", "export ", "import "],
            ".tsx": ["interface ", "type ", "export ", "import ", "return ("],
            ".css": ["{", "}", "display:", "margin:", "padding:"],
            ".html": ["<!DOCTYPE", "<html", "<div", "<style", "<body"],
        }

        checks = indicators.get(extension, ["function ", "const ", "import "])
        lines = [line for line in response.strip().splitlines() if line.strip()]
        if not lines:
            return None, "empty_raw_response"

        code_like = sum(1 for line in lines if any(token in line for token in checks))
        if code_like / len(lines) >= 0.3:
            return response.strip(), "raw_response"
        return None, "not_code_like"

    def _extract_stripped(self, response: str) -> Tuple[Optional[str], str]:
        code_lines = []
        for line in response.splitlines():
            stripped = line.strip()
            if stripped.startswith("Here") or stripped.startswith("This") or stripped.startswith("Explanation:"):
                if not any(token in stripped for token in ["=", "(", "{", ";", "<", ":"]):
                    continue
            if stripped.startswith("Note:"):
                continue
            code_lines.append(line)

        code = "\n".join(code_lines).strip()
        if code:
            return code, "stripped"
        return None, "strip_failed"

    def _validate(self, code: str, extension: str) -> Optional[str]:
        if extension in {".jsx", ".js", ".ts", ".tsx"}:
            opens = code.count("{") + code.count("(") + code.count("[")
            closes = code.count("}") + code.count(")") + code.count("]")
            if abs(opens - closes) > 2:
                return f"Unbalanced brackets: {opens} opens, {closes} closes"

        if extension == ".css" and "{" not in code:
            return "No CSS rule blocks found"

        if code.rstrip().endswith("...") or code.rstrip().endswith("// ..."):
            return "Response appears truncated"

        return None

    def cleanup(self) -> None:
        """Delete only this instance's own files."""
        if self._attempt_dir is not None:
            shutil.rmtree(self._attempt_dir, ignore_errors=True)
            self._attempt_dir = None
