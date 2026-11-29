"""S6 sandbox (docs/research/S6_spec.md §1.1–§1.3). No Docker needed: every test checks the command
line, the image hash or the run loop with a stubbed subprocess."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from router.live import sandbox
from router.settings import BENCHMARK_DIR

IMG = "llm-webdev-benchmark:s6-000000000000"


def _args(task="API-001"):
    return sandbox.docker_args(task, IMG, "s6-test")


# ------------------------------------------------------------------------------------ flags
def test_built_command_has_every_isolation_flag():
    a = _args()
    head = a[: a.index(IMG)]
    pairs = {(head[i], head[i + 1]) for i in range(len(head) - 1)}
    for pair in [("--network", "none"), ("--user", "65534:65534"), ("--cap-drop", "ALL"),
                 ("--security-opt", "no-new-privileges"), ("--name", "s6-test"),
                 ("--cpus", "2.0"), ("--memory", "2g"), ("--memory-swap", "2g"),
                 ("--pids-limit", "512"), ("--entrypoint", "env")]:
        assert pair in pairs, pair
    assert "--read-only" in head and "--rm" in head
    tmpfs = [head[i + 1] for i, x in enumerate(head) if x == "--tmpfs"]
    assert sorted(t.split(":")[0] for t in tmpfs) == ["/benchmark/solutions/api", "/tmp"]
    assert a[a.index(IMG) + 1] == "-i"           # env -i: empty environment in the container
    sandbox.check_args(a)


def test_no_host_mount_or_host_env_in_command():
    a = _args("BF-001")
    head = a[: a.index(IMG)]
    for bad in ("-v", "--volume", "--mount", "-e", "--env", "--env-file", "--privileged"):
        assert bad not in head
    env = a[a.index(IMG) + 2: a.index("node")]
    assert dict(e.split("=", 1) for e in env).keys() == {k for k, _ in sandbox.CONTAINER_ENV}
    assert not any("KEY" in e or "TOKEN" in e or "DATABASE" in e for e in env)


@pytest.mark.parametrize("drop", ["--network", "--read-only", "--user", "--pids-limit", "--cap-drop",
                                  "--security-opt", "--memory", "--cpus", "--rm", "--name"])
def test_check_args_refuses_a_missing_flag(drop):
    a = _args()
    i = a.index(drop)
    del a[i: i + (1 if drop in ("--read-only", "--rm") else 2)]
    with pytest.raises(PermissionError):
        sandbox.check_args(a)


@pytest.mark.parametrize("extra", [["-v", "/:/host"], ["--volume=/x:/y"], ["-e", "SECRET=1"],
                                   ["--env-file", ".env"], ["--network=host"], ["--privileged"],
                                   ["--mount", "type=bind,src=/,dst=/h"], ["--cap-add", "SYS_ADMIN"],
                                   ["--tmpfs", "/etc:rw"]])
def test_check_args_refuses_host_exposure(extra):
    a = _args()
    i = a.index("--entrypoint")
    a[i:i] = extra
    with pytest.raises(PermissionError):
        sandbox.check_args(a)


def test_check_args_refuses_unequal_swap():
    a = _args()
    a[a.index("--memory-swap") + 1] = "8g"
    with pytest.raises(PermissionError):
        sandbox.check_args(a)


@pytest.mark.parametrize("task,target", [("API-013", "solutions/api/API-013.js"),
                                         ("CSS-012", "solutions/css/CSS-012.html"),
                                         ("BF-001", "solutions/bugfix/BF-001.fixed.jsx"),
                                         ("TS-001", "solutions/typescript/TS-001.ts"),
                                         ("FE-001", "solutions/frontend/FE-001.jsx")])
def test_target_paths_match_phase5(task, target):
    assert sandbox.target_path(task) == target
    assert (BENCHMARK_DIR / target).is_file()


# ------------------------------------------------------------------------------------ image
def _copy_bench(tmp_path: Path) -> Path:
    dst = tmp_path / "benchmark"
    for name in sandbox.COPIED_FILES + (sandbox.DOCKERFILE,):
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(BENCHMARK_DIR / name, dst / name)
    (dst / "s6").mkdir()
    shutil.copy(BENCHMARK_DIR / sandbox.BOOT, dst / sandbox.BOOT)
    for d in sandbox.COPIED_DIRS:
        shutil.copytree(BENCHMARK_DIR / d, dst / d)
    return dst


def test_content_hash_tracks_copied_files_only(tmp_path):
    b = _copy_bench(tmp_path)
    h0 = sandbox.content_hash(b)
    assert sandbox.content_hash(b) == h0
    (b / "README.md").write_text("not copied into the image")
    assert sandbox.content_hash(b) == h0
    t = b / "tests" / "api" / "API-001.test.js"
    t.write_bytes(t.read_bytes() + b" ")
    h1 = sandbox.content_hash(b)
    assert h1 != h0
    (b / "scripts" / "run-task.sh").write_text("changed")
    assert sandbox.content_hash(b) not in (h0, h1)
    assert sandbox.image_tag(b) == f"llm-webdev-benchmark:s6-{sandbox.content_hash(b)[:12]}"


class _FakeDocker:
    """Records docker calls; `images` maps a reference to (id, layers)."""
    def __init__(self, images, daemon=True, build_layers=None):
        self.images, self.daemon, self.calls, self.build_layers = dict(images), daemon, [], build_layers

    def __call__(self, args, **kw):
        self.calls.append(list(args))
        ok = lambda out="": subprocess.CompletedProcess(args, 0, out, "")
        bad = subprocess.CompletedProcess(args, 1, "", "no such image")
        if args[:2] == ["docker", "info"]:
            return ok("29.9.3") if self.daemon else bad
        if args[:3] == ["docker", "image", "inspect"]:
            ref, fmt = args[3], args[5]
            if ref not in self.images:
                return bad
            iid, layers = self.images[ref]
            return ok(iid if fmt == "{{.Id}}" else json.dumps(layers))
        if args[:2] == ["docker", "tag"]:
            self.images[args[3]] = self.images[args[2]]
            return ok()
        if args[:2] == ["docker", "build"]:
            tag = args[args.index("-t") + 1]
            self.images[tag] = ("sha256:new", self.build_layers)
            return ok()
        if args[:3] == ["docker", "image", "rm"]:
            self.images.pop(args[3], None)
            return ok()
        raise AssertionError(args)


BASE = (sandbox.BASE_IMAGE_ID, ["l1", "l2"])


def test_ensure_image_builds_only_when_tag_missing_and_checks_lineage():
    fake = _FakeDocker({sandbox.BASE_IMAGE_ID: BASE}, build_layers=["l1", "l2", "l3"])
    tag = sandbox.ensure_image(run=fake)
    assert any(c[:2] == ["docker", "build"] and "--pull=false" in c for c in fake.calls)
    n = len(fake.calls)
    assert sandbox.ensure_image(run=fake) == tag
    assert not any(c[:2] == ["docker", "build"] for c in fake.calls[n:])


def test_ensure_image_rejects_an_image_not_built_on_the_pinned_base():
    fake = _FakeDocker({sandbox.BASE_IMAGE_ID: BASE}, build_layers=["other", "l3"])
    with pytest.raises(RuntimeError, match="not built on"):
        sandbox.ensure_image(run=fake)
    assert sandbox.image_tag() not in fake.images


def test_ensure_image_needs_the_daemon_and_the_local_base():
    with pytest.raises(RuntimeError, match="daemon"):
        sandbox.ensure_image(run=_FakeDocker({}, daemon=False))
    with pytest.raises(RuntimeError, match="not present locally"):
        sandbox.ensure_image(run=_FakeDocker({}))


# ------------------------------------------------------------------------------------ run loop
def test_run_code_sends_payload_on_stdin_and_kills_by_name_on_timeout():
    calls = []

    def fake(args, **kw):
        calls.append((list(args), kw))
        if args[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(args, kw["timeout"])
        return subprocess.CompletedProcess(args, 0, "", "")

    res = sandbox.run_code("API-001", "module.exports = 1", image=IMG, run=fake)
    run_args, kw = calls[0]
    payload = json.loads(kw["input"])
    assert payload == {"task_id": "API-001", "target": "solutions/api/API-001.js",
                       "code": "module.exports = 1", "timeout_s": 120.0}
    assert kw["timeout"] == 180.0
    name = run_args[run_args.index("--name") + 1]
    assert calls[1][0] == ["docker", "kill", name]
    assert res["host_timeout"] is True and res["container_name"] == name


def test_run_code_parses_the_result_line():
    line = sandbox.RESULT_MARK + json.dumps({"exit_code": 0, "runner": "jest", "report": {}})

    def fake(args, **kw):
        return subprocess.CompletedProcess(args, 0, "noise\n" + line + "\n", "")

    res = sandbox.run_code("API-001", "x", image=IMG, run=fake)
    assert res["exit_code"] == 0 and res["host_timeout"] is False and res["docker_exit"] == 0


def test_run_code_refuses_before_starting_when_flags_are_wrong(monkeypatch):
    monkeypatch.setattr(sandbox, "docker_args", lambda *a, **k: ["docker", "run", "-v", "/:/h", IMG])
    started = []
    with pytest.raises(PermissionError):
        sandbox.run_code("API-001", "x", image=IMG, run=lambda *a, **k: started.append(a))
    assert started == []


def test_docker_run_sh_has_no_direct_docker_run():
    text = (BENCHMARK_DIR / "docker-run.sh").read_text()
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    assert "docker run" not in code and "docker_run" not in code
    assert "router.live.sandbox" in code
