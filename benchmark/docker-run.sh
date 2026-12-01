#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"




resolve_task() {
  local task_id="$1"
  case "$task_id" in
    FE-*) echo "frontend" ;;
    API-*) echo "api" ;;
    CSS-*) echo "css" ;;
    TS-*) echo "typescript" ;;
    BF-*) echo "bugfix" ;;
    *) echo "unknown" ;;
  esac
}

resolve_ext() {
  local task_id="$1"
  local category
  category="$(resolve_task "$task_id")"
  local task_file="tasks/${category}/${task_id}.json"

  if [[ -f "$task_file" ]]; then
    python3 -c "import json; print(json.load(open('$task_file'))['expected_output']['extension'])" 2>/dev/null && return
  fi

  case "$category" in
    frontend) echo ".jsx" ;;
    api) echo ".js" ;;
    css) echo ".css" ;;
    typescript) echo ".ts" ;;
    bugfix) echo ".jsx" ;;
    *) echo ".js" ;;
  esac
}

resolve_target() {
  local task_id="$1"
  local category
  category="$(resolve_task "$task_id")"
  local ext
  ext="$(resolve_ext "$task_id")"

  if [[ "$category" == "bugfix" ]]; then
    echo "/benchmark/solutions/bugfix/${task_id}.fixed${ext}"
  else
    echo "/benchmark/solutions/${category}/${task_id}${ext}"
  fi
}

# S6 (docs/research/S6_spec.md §1.5): every command that executes test code or a candidate goes
# through the Python sandbox, which refuses to start a container without --network none, a
# non-root user, a read-only root, limits and no host mounts. This script no longer calls
# `docker run` itself.
REPO_DIR="$(cd "$ROOT_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO_DIR/pipeline/venv/bin/python}"

sandbox() {
  (cd "$REPO_DIR" && "$PYTHON" -m router.live.sandbox "$@")
}

cmd_build() {
  sandbox build
}

cmd_validate() {
  local file task_id
  for file in tasks/*/*.json; do
    task_id="$(basename "$file" .json)"
    echo "${task_id} $(sandbox task "$task_id")"
  done
}

cmd_task() {
  local task_id="${1:?Usage: ./docker-run.sh task <TASK_ID>}"
  sandbox task "$task_id"
}

cmd_eval() {
  local task_id="${1:?Usage: ./docker-run.sh eval <TASK_ID> <FILE>}"
  local llm_file="${2:?Usage: ./docker-run.sh eval <TASK_ID> <FILE>}"

  if [[ ! -f "$llm_file" ]]; then
    echo "Error: file not found: $llm_file"
    exit 1
  fi
  if [[ "$(resolve_task "$task_id")" == "unknown" ]]; then
    echo "Error: unsupported task id: $task_id"
    exit 1
  fi
  sandbox eval "$task_id" "$(realpath "$llm_file")"
}

cmd_eval_all() {
  local dir="${1:?Usage: ./docker-run.sh eval-all <DIR>}"

  if [[ ! -d "$dir" ]]; then
    echo "Error: directory not found: $dir"
    exit 1
  fi

  echo "task_id,pass,total,status" > "$dir/results.csv"

  local file
  for file in "$dir"/*; do
    [[ -f "$file" ]] || continue

    local basename
    basename="$(basename "$file")"
    local task_id
    task_id="$(echo "$basename" | sed -E 's/\.(fixed\.)?(jsx|js|ts|tsx|css|html)$//')"

    local category
    category="$(resolve_task "$task_id")"
    [[ "$category" == "unknown" ]] && continue

    echo "Evaluating ${task_id}..."
    local output
    output="$(cmd_eval "$task_id" "$file" 2>&1)" || true

    local tests_passed
    tests_passed="$(echo "$output" | grep -oE '"passed": [0-9]+' | tail -1 | grep -oE '[0-9]+' || echo 0)"
    local tests_total
    tests_total="$(echo "$output" | grep -oE '"collected": [0-9]+' | tail -1 | grep -oE '[0-9]+' || echo 0)"
    local status="FAIL"

    if [[ "${tests_total:-0}" -gt 0 && "${tests_passed:-0}" == "${tests_total:-0}" ]]; then
      status="PASS"
    fi

    echo "${task_id},${tests_passed:-0},${tests_total:-0},${status}" >> "$dir/results.csv"
    echo "  -> ${status} (${tests_passed:-0}/${tests_total:-0})"
  done

  echo "Results saved to $dir/results.csv"
}

case "${1:-help}" in
  build)
    cmd_build
    ;;
  validate)
    cmd_validate
    ;;
  task)
    shift
    cmd_task "$@"
    ;;
  eval)
    shift
    cmd_eval "$@"
    ;;
  eval-all)
    shift
    cmd_eval_all "$@"
    ;;
  *)
    echo "LLM Web Benchmark Docker Runner"
    echo
    echo "Usage:"
    echo "  ./docker-run.sh build"
    echo "  ./docker-run.sh validate"
    echo "  ./docker-run.sh task <TASK_ID>"
    echo "  ./docker-run.sh eval <TASK_ID> <FILE>"
    echo "  ./docker-run.sh eval-all <DIR>"
    ;;
esac
