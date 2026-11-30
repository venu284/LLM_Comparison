"""S6 sandbox for the 65 web-dev tasks (docs/research/S6_spec.md §1.1–§1.3).

Model outputs and the benchmark's own test code are untrusted. They run only in a fresh container
started with:

- `--network none`;
- a non-root user (65534, `nobody`);
- `--read-only`, with tmpfs only where the harness writes: the task's `solutions/<category>`
  directory (the candidate lands at the path Phase 5 used, as the only file there) and `/tmp`;
- CPU, memory (swap equal to memory), PID and wall-time limits;
- `--cap-drop ALL` and `no-new-privileges`;
- no host mount and no host environment: the container starts `env -i` with a fixed list, and the
  candidate reaches it as JSON on stdin.

`check_args` refuses any command line that lacks one of these or carries a mount, volume, env or
host-network flag; `run_code` calls it before every start. The image is the derived image of §1.2,
tagged by the content hash of everything it copies (`content_hash`), and is ensured before any
timing starts.

CLI (used by `benchmark/docker-run.sh`):
    python -m router.live.sandbox build
    python -m router.live.sandbox eval TASK_ID FILE
    python -m router.live.sandbox task TASK_ID          # the reference solution
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from router.settings import BENCHMARK_DIR

BASE_IMAGE_ID = "sha256:518d463199dda9f649a0f5d8c6df49f118c43ea46c2c138fcceb2d76fd4f6fc9"
IMAGE_REPO = "llm-webdev-benchmark"
BASE_TAG = f"{IMAGE_REPO}:s6-base"
USER = "65534:65534"
RESULT_MARK = "@@S6RESULT@@"
DOCKERFILE = "Dockerfile.s6"
BOOT = "s6/boot.js"
# Everything Dockerfile.s6 copies, relative to benchmark/. The content hash covers exactly these
# plus the Dockerfile, the boot program and the base image id.
COPIED_FILES = ("jest.config.js", "playwright.config.js", "tsconfig.json")
COPIED_DIRS = ("tests", "tasks", "solutions", "fixtures", "scripts")
CATEGORIES = {"FE": "frontend", "API": "api", "CSS": "css", "TS": "typescript", "BF": "bugfix"}
CONTAINER_ENV = (
    ("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
    ("HOME", "/tmp"),
    ("TMPDIR", "/tmp"),
    ("CI", "1"),
    ("BUGFIX_VARIANT", "fixed"),
    ("PLAYWRIGHT_BROWSERS_PATH", "/opt/ms-playwright"),
)
FORBIDDEN = ("-v", "--volume", "--mount", "-e", "--env", "--env-file", "--privileged", "--pid",
             "--ipc", "--userns", "--device", "--cap-add", "-p", "--publish")
FORBIDDEN_PREFIXES = ("--volume=", "--mount=", "--env=", "--env-file=", "-v=", "--network=host",
                      "--net=host", "--publish=", "--device=", "--cap-add=")


@dataclass(frozen=True)
class Limits:
    """Spec §1.1, open point S1 (a)."""
    cpus: float = 2.0
    memory: str = "2g"
    pids: int = 512
    shm: str = "1g"
    tmpfs_size: str = "512m"
    timeout_s: float = 120.0     # in-container limit on the test command
    wall_s: float = 180.0        # host-side limit on the whole container
    profile: str = "p5"          # spec §1.8: "p5" (S6.6 settings) or "live"
    pw_timeout_ms: int | None = None   # Playwright per-test timeout; required by "live"

    def __post_init__(self):
        if self.profile not in ("p5", "live"):
            raise ValueError(f"unknown profile {self.profile!r}")
        if self.profile == "live" and (self.pw_timeout_ms is None or self.pw_timeout_ms < 10_000):
            raise ValueError("the live profile needs pw_timeout_ms >= 10000 (spec §1.8)")
        if self.profile == "p5" and self.pw_timeout_ms is not None:
            raise ValueError("the p5 profile keeps Playwright's default timeout")


def live_limits(pw_timeout_ms: int) -> Limits:
    """The spec §1.8 live profile: the §1.1 limits, Jest --forceExit, Playwright --timeout."""
    return Limits(profile="live", pw_timeout_ms=int(pw_timeout_ms))


def payload_for(task_id: str, code: str, limits: Limits, benchmark_dir: Path = BENCHMARK_DIR) -> dict:
    """The stdin payload for boot.js. The p5 payload is exactly the S6.6 one (no profile keys)."""
    payload = {"task_id": task_id, "target": target_path(task_id, benchmark_dir), "code": code,
               "timeout_s": limits.timeout_s}
    if limits.profile != "p5":
        payload.update(profile=limits.profile, pw_timeout_ms=limits.pw_timeout_ms)
    return payload


# ------------------------------------------------------------------------------------ tasks
def category(task_id: str) -> str:
    prefix = task_id.split("-")[0]
    if prefix not in CATEGORIES:
        raise ValueError(f"unsupported task id: {task_id}")
    return CATEGORIES[prefix]


def task_spec(task_id: str, benchmark_dir: Path = BENCHMARK_DIR) -> dict:
    return json.loads((benchmark_dir / "tasks" / category(task_id) / f"{task_id}.json").read_text())


def target_path(task_id: str, benchmark_dir: Path = BENCHMARK_DIR) -> str:
    """The candidate's path inside /benchmark, as `docker-run.sh resolve_target` gave it."""
    ext = task_spec(task_id, benchmark_dir)["expected_output"]["extension"]
    cat = category(task_id)
    if cat == "bugfix":
        return f"solutions/bugfix/{task_id}.fixed{ext}"
    return f"solutions/{cat}/{task_id}{ext}"


def reference_path(task_id: str, benchmark_dir: Path = BENCHMARK_DIR) -> Path:
    return benchmark_dir / target_path(task_id, benchmark_dir)


# ------------------------------------------------------------------------------------ image
def _copied_paths(benchmark_dir: Path) -> list[Path]:
    paths = [benchmark_dir / f for f in COPIED_FILES]
    for d in COPIED_DIRS:
        paths += [p for p in (benchmark_dir / d).rglob("*") if p.is_file()]
    paths += [benchmark_dir / DOCKERFILE, benchmark_dir / BOOT]
    return sorted(set(paths), key=lambda p: p.relative_to(benchmark_dir).as_posix())


def content_hash(benchmark_dir: Path = BENCHMARK_DIR) -> str:
    """SHA-256 over the base image id and every copied file's repo-relative path and bytes."""
    h = hashlib.sha256()
    h.update(BASE_IMAGE_ID.encode())
    for p in _copied_paths(benchmark_dir):
        rel = p.relative_to(benchmark_dir).as_posix().encode()
        data = p.read_bytes()
        h.update(len(rel).to_bytes(4, "big") + rel + len(data).to_bytes(8, "big") + data)
    return h.hexdigest()


def image_tag(benchmark_dir: Path = BENCHMARK_DIR) -> str:
    return f"{IMAGE_REPO}:s6-{content_hash(benchmark_dir)[:12]}"


Runner = Callable[..., subprocess.CompletedProcess]


def _inspect(ref: str, fmt: str, run: Runner) -> str | None:
    r = run(["docker", "image", "inspect", ref, "--format", fmt], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def ensure_image(benchmark_dir: Path = BENCHMARK_DIR, run: Runner = subprocess.run) -> str:
    """Build the derived image if its content-hash tag is missing; return the tag.

    BuildKit resolves `FROM sha256:<id>` against a registry, so the base is reached through the
    local tag `BASE_TAG`, set here from `BASE_IMAGE_ID` and checked against it. After a build, the
    new image's layers must start with the base's layers, which shows it was built on the pinned
    base and not on a pulled image."""
    tag = image_tag(benchmark_dir)
    if run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True,
           text=True).returncode != 0:
        raise RuntimeError("the Docker daemon is not running; ask the user to start it")
    if _inspect(tag, "{{.Id}}", run):
        return tag
    if _inspect(BASE_IMAGE_ID, "{{.Id}}", run) != BASE_IMAGE_ID:
        raise RuntimeError(f"the pinned base image {BASE_IMAGE_ID} is not present locally")
    run(["docker", "tag", BASE_IMAGE_ID, BASE_TAG], capture_output=True, check=True)
    if _inspect(BASE_TAG, "{{.Id}}", run) != BASE_IMAGE_ID:
        raise RuntimeError(f"{BASE_TAG} does not resolve to {BASE_IMAGE_ID}")
    build = run(["docker", "build", "--pull=false", "-t", tag, "-f", DOCKERFILE, "."],
                cwd=str(benchmark_dir), capture_output=True, text=True)
    if build.returncode != 0:
        raise RuntimeError(f"image build failed for {tag}:\n{(build.stderr or '')[-4000:]}")
    base_layers = json.loads(_inspect(BASE_IMAGE_ID, "{{json .RootFS.Layers}}", run) or "[]")
    new_layers = json.loads(_inspect(tag, "{{json .RootFS.Layers}}", run) or "[]")
    if not base_layers or new_layers[:len(base_layers)] != base_layers:
        run(["docker", "image", "rm", tag], capture_output=True)
        raise RuntimeError(f"{tag} is not built on {BASE_IMAGE_ID}; removed")
    return tag


# ------------------------------------------------------------------------------------ command
def docker_args(task_id: str, image: str, name: str, limits: Limits = Limits()) -> list[str]:
    cat = category(task_id)
    tmpfs = f"rw,exec,size={limits.tmpfs_size},uid=65534,gid=65534,mode=0755"
    args = ["docker", "run", "--rm", "-i", "--name", name,
            "--network", "none", "--read-only",
            "--tmpfs", f"/benchmark/solutions/{cat}:{tmpfs}",
            "--tmpfs", f"/tmp:{tmpfs}",
            "--shm-size", limits.shm,
            "--user", USER, "--cpus", str(limits.cpus), "--memory", limits.memory,
            "--memory-swap", limits.memory, "--pids-limit", str(limits.pids),
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--workdir", "/benchmark",
            "--entrypoint", "env", image, "-i", *(f"{k}={v}" for k, v in CONTAINER_ENV),
            "node", "/opt/s6/boot.js"]
    return args


def check_args(args: list[str]) -> None:
    """Refuse to start unless every isolation flag is present and nothing exposes the host."""
    def value_of(flag):
        return [args[i + 1] for i, a in enumerate(args[:-1]) if a == flag]

    # The image follows `--entrypoint env`; everything before it is a docker flag.
    try:
        image_at = args.index("--entrypoint") + 2
    except ValueError:
        image_at = len(args)
    head = args[:image_at]
    after_image = args[image_at + 1] if image_at + 1 < len(args) else None
    missing = []
    for flag, value in (("--network", "none"), ("--user", USER), ("--cap-drop", "ALL"),
                        ("--security-opt", "no-new-privileges")):
        if value not in value_of(flag):
            missing.append(f"{flag} {value}")
    for flag in ("--read-only", "--rm"):
        if flag not in head:
            missing.append(flag)
    for flag in ("--cpus", "--memory", "--memory-swap", "--pids-limit", "--name"):
        if not value_of(flag):
            missing.append(flag)
    mem, swap = value_of("--memory"), value_of("--memory-swap")
    if mem and swap and mem != swap:
        missing.append("--memory-swap equal to --memory")
    if not any(v.startswith("/tmp:") for v in value_of("--tmpfs")):
        missing.append("--tmpfs /tmp")
    if value_of("--entrypoint") != ["env"] or after_image != "-i":
        missing.append("--entrypoint env -i (empty environment)")
    bad = [a for a in head if a in FORBIDDEN or a.startswith(FORBIDDEN_PREFIXES)]
    bad += [v for v in value_of("--tmpfs") if not v.startswith(("/tmp:", "/benchmark/solutions/"))]
    if missing or bad:
        raise PermissionError(f"sandbox refused: missing {missing}, forbidden {bad}")


# ------------------------------------------------------------------------------------ run
def run_code(task_id: str, code: str, *, image: str, limits: Limits = Limits(),
             run: Runner = subprocess.run, benchmark_dir: Path = BENCHMARK_DIR) -> dict:
    """Run one candidate in a fresh sandbox. The image must already exist (`ensure_image`), so the
    measured time never includes a build. Returns the boot program's result dict plus
    `host_timeout`, `docker_exit`, `container_s` and `container_name`."""
    name = f"s6-{uuid.uuid4().hex[:12]}"
    args = docker_args(task_id, image, name, limits)
    check_args(args)
    payload = payload_for(task_id, code, limits, benchmark_dir)
    t0 = time.monotonic()
    try:
        r = run(args, input=json.dumps(payload), capture_output=True, text=True,
                timeout=limits.wall_s)
    except subprocess.TimeoutExpired:
        run(["docker", "kill", name], capture_output=True)
        return {"host_timeout": True, "docker_exit": None, "container_name": name,
                "container_s": round(time.monotonic() - t0, 3)}
    line = next((l for l in (r.stdout or "").splitlines() if l.startswith(RESULT_MARK)), None)
    out = json.loads(line[len(RESULT_MARK):]) if line else {
        "boot_error": f"no result line; docker exit {r.returncode}: {(r.stderr or '')[-2000:]}"}
    out.update(host_timeout=False, docker_exit=r.returncode, container_name=name,
               container_s=round(time.monotonic() - t0, 3))
    return out


# ------------------------------------------------------------------------------------ CLI
def _summary(res: dict) -> str:
    from router.live import results
    rows = results.tests_from_result(res)
    counts = {}
    for _, state in rows:
        counts[state] = counts.get(state, 0) + 1
    return json.dumps({"collected": len(rows), "states": counts, "exit": res.get("exit_code"),
                       "timed_out": res.get("timed_out"), "elapsed_s": res.get("elapsed_s"),
                       "boot_error": res.get("boot_error")})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m router.live.sandbox")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    e = sub.add_parser("eval")
    e.add_argument("task_id")
    e.add_argument("file")
    t = sub.add_parser("task")
    t.add_argument("task_id")
    a = p.parse_args(argv)
    image = ensure_image()
    if a.cmd == "build":
        print(image)
        return 0
    code = Path(a.file).read_text() if a.cmd == "eval" else reference_path(a.task_id).read_text()
    print(_summary(run_code(a.task_id, code, image=image)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
