"""The S7 entry point and the freeze manifest (docs/research/S5_5_spec.md §9.7): the candidate list is
read only from the manifest, the tag check, the refusal of evaluation tasks, and the manifest's
contents against the rulings and the pins."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from router.baselines import embeddings
from router.experiments import s7_run
from router.experiments.s5_5_grid import MS_EXT
from router.sim import selection, stats

REPO = Path(__file__).resolve().parents[2]
HAVE_MANIFEST = s7_run.MANIFEST.exists()


def toy_manifest(margins=(0.0, 0.02)):
    return {"list_a": [{"family": "v1", "constructor": "RouterV1",
                        "params": {"mode": "escalate", "margin": m},
                        "name": "router_v1" if m == 0.02 else f"router_v1_m{m:g}"} for m in margins],
            "selection_rule": {"module": "router.sim.selection", "factory": "make_rule",
                               "references": [{"name": "best_single", "constructor": "BestSingle"},
                                              {"name": "cellbest_pred", "constructor": "CellBest",
                                               "args": ["pred"]}]}}


def test_candidates_come_from_the_manifest_only(tmp_path):
    for margins in ((0.0, 0.02), (0.05, 0.1, 0.3)):
        p = tmp_path / "m.json"
        p.write_text(json.dumps(toy_manifest(margins)))
        man, raw = s7_run.load(p)
        built = s7_run.list_a(man)
        assert [b.name for b in built] == [e["name"] for e in man["list_a"]]
        assert [b.margin for b in built] == list(margins)
        assert s7_run.selection_rule(man).order == [e["name"] for e in man["list_a"]]
        assert [r.name for r in s7_run.references(man)] == ["best_single", "cellbest_pred"]
    src = (REPO / "router" / "experiments" / "s7_run.py").read_text()
    for banned in ("MS_EXT", "traced(", "s5_e2", "s5_5_grid", "default_baselines"):
        assert banned not in src, banned


def test_a_wrong_entry_name_is_refused():
    man = toy_manifest()
    man["list_a"][0]["name"] = "router_v1_m0.5"
    with pytest.raises(s7_run.ManifestMismatch):
        s7_run.list_a(man)


def _fake_git(monkeypatch, *, commit="c" * 40, tagged=b"{}", last=None):
    def git(*args):
        if args[0] == "rev-parse":
            return commit + "\n"
        if args[0] == "log":
            return (last or commit) + "\n"
        raise AssertionError(args)
    monkeypatch.setattr(s7_run, "_git", git)
    monkeypatch.setattr(s7_run, "_git_bytes", lambda *a: tagged)


def test_verify_checks_the_tag_points_at_the_manifest_commit(monkeypatch):
    raw = b'{"x": 1}\n'
    man = {"selection_rule": {"path": "router/sim/selection.py",
                              "sha256": hashlib.sha256((REPO / "router/sim/selection.py").read_bytes()).hexdigest()},
           "embedding": {"revision": embeddings.MINILM_REVISION, "files_sha256": embeddings.MINILM_SHA256}}
    with pytest.raises(s7_run.ManifestMismatch, match="tag"):
        s7_run.verify("", man, raw)
    _fake_git(monkeypatch, tagged=b'{"x": 2}\n')
    with pytest.raises(s7_run.ManifestMismatch, match="differs from the loaded"):
        s7_run.verify("t", man, raw, check_predictor=False)
    _fake_git(monkeypatch, tagged=raw, last="d" * 40)
    with pytest.raises(s7_run.ManifestMismatch, match="not at the manifest's commit"):
        s7_run.verify("t", man, raw, check_predictor=False)
    bad = {**man, "selection_rule": {**man["selection_rule"], "sha256": "0" * 64}}
    _fake_git(monkeypatch, tagged=raw)
    with pytest.raises(s7_run.ManifestMismatch, match="selection rule"):
        s7_run.verify("t", bad, raw, check_predictor=False)
    if embeddings.MINILM_DIR.is_dir():
        assert s7_run.verify("t", man, raw, check_predictor=False) == "c" * 40


def test_a_missing_tag_is_refused():
    raw = b"{}"
    with pytest.raises(s7_run.ManifestMismatch):
        s7_run.verify("no-such-tag-s5-5-test", {}, raw)


@pytest.mark.skipif(not HAVE_MANIFEST, reason="manifest not written yet")
def test_run_s71_refuses_without_a_verified_tag():
    with pytest.raises(s7_run.ManifestMismatch):
        s7_run.run_s71("no-such-tag-s5-5-test")


def test_dry_run_refuses_evaluation_tasks():
    from router.baselines.common import Context
    from router.data import splits as S
    from router.data.audit import build_views, load_release
    from router.sim.verifier import ReplayVerifier
    h = build_views(load_release())["headline"]
    ts = S.task_splits().set_index("task_id")
    ev = [t for t in h.tasks if ts.at[t, "split"] == S.EVAL][:30]
    dv = [t for t in h.tasks if ts.at[t, "split"] == S.DEV][:30]
    m = h.subset(ev + dv)
    ctx = Context(ReplayVerifier.from_x13(), problem_of=ts.problem_id)
    with pytest.raises(stats.EvaluationPopulationRefused):
        s7_run.dev_dry_run(toy_manifest(), m, ctx, 0)


# ---------------------------------------------------------------- the committed manifest
@pytest.mark.skipif(not HAVE_MANIFEST, reason="manifest not written yet")
def test_manifest_matches_rulings_and_pins():
    man, raw = s7_run.load()
    names = [e["name"] for e in man["list_a"]]
    v1 = [e for e in man["list_a"] if e["family"] in ("v1", "v1_accept")]
    assert [e["params"]["margin"] for e in v1] == list(MS_EXT) * 2
    assert [e["params"]["mode"] for e in v1] == ["escalate"] * len(MS_EXT) + ["accept"] * len(MS_EXT)
    assert names[:len(v1)] == [e["name"] for e in v1]                   # v1 first (manifest order)
    k5 = man["keep_decisions"]["K5_d_gate_seed"]
    for fam, kept in k5.items():
        assert any(e["family"] == fam for e in man["list_a"]) == kept
    assert not any(e["family"] in ("v4", "v4_accept") for e in man["list_a"]) \
        or any(man["keep_decisions"]["K4_b_gate_seed"].values())
    assert [b.name for b in s7_run.list_a(man, pool=None)] == names
    sr = man["selection_rule"]
    assert sr["sha256"] == hashlib.sha256((REPO / sr["path"]).read_bytes()).hexdigest()
    assert sr["stream"]["id"] == stats.STREAM_IDS["s7_select_boot"] == 46
    assert sr["n_boot"] == selection.N_BOOT and sr["threshold_points"] == selection.THRESHOLD
    for name, i in man["streams"].items():
        assert stats.STREAM_IDS[name] == i
    assert sorted(man["streams"].values()) == list(range(40, 47))
    assert man["embedding"]["files_sha256"] == embeddings.MINILM_SHA256
    assert man["embedding"]["revision"] == embeddings.MINILM_REVISION
    s2 = json.loads((REPO / "router/experiments/out/s2_baselines.json").read_text())
    assert man["cell_predictor"]["training_record_sha256"] == \
        s2["predictor"]["frozen"]["training_record_sha256"]
    assert man["cell_predictor"]["n_train"] == s2["predictor"]["frozen"]["n_train"]
    stated = (REPO / "docs/research/S7_frozen.md").read_text()
    assert hashlib.sha256(raw).hexdigest() in stated
