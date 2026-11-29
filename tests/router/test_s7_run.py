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


# ------------------------------------------------- the cell predictor per population (mechanics)
def _mechanics_manifest(**modes):
    """The committed manifest's cell predictor, with list (a) cut to one v1 point per mode."""
    man, _ = s7_run.load()
    man = json.loads(json.dumps(man))
    man["list_a"] = [e for e in man["list_a"] if e["name"] in ("router_v1", "router_v1_accept")]
    for pop, mode in modes.items():
        man["cell_predictor"]["by_population"][pop]["mode"] = mode
    return man


def _reads(monkeypatch, man, m, population, ctx):
    """Fits every candidate and reference on four development folds and scores the fifth; returns
    policy name -> the ids of the cell predictors it read. No figure is kept: on development tasks
    the frozen predictor has seen the scored tasks."""
    from router.baselines.cells import CellPredictor
    seen, current = {}, [None]
    orig = CellPredictor.predict_one

    def spy(self, text):
        seen.setdefault(current[0], set()).add(id(self))
        return orig(self, text)
    monkeypatch.setattr(CellPredictor, "predict_one", spy)
    folds = stats.dev_folds(m.tasks, 0)
    train, test = list(folds.index[folds != 0]), list(folds.index[folds == 0])
    cands, refs = s7_run.candidates(man, m, ctx, 0, population=population)
    for c in cands + refs:
        current[0] = c.name
        seen.setdefault(c.name, set())
        c.fit(train).score(test)
    return seen


@pytest.mark.skipif(not HAVE_MANIFEST, reason="manifest not written yet")
def test_each_policy_reads_the_predictor_the_field_names(monkeypatch):
    from router.experiments.s4_v1 import inputs
    from router.experiments.s5_e2 import context
    d = inputs()
    ctx = context(d, 0)
    frozen = id(s7_run.frozen_cell_predictor()[0])
    man = _mechanics_manifest()
    assert s7_run.predictor_mode(man, "headline") == s7_run.FROZEN
    assert s7_run.predictor_mode(man, "sensitivity") == s7_run.REFIT
    readers = ("router_v1", "router_v1_accept", "cellbest_pred")

    head = _reads(monkeypatch, man, d["mats"]["headline"], "headline", ctx)
    assert set(head) == set(readers) | {"best_single"}
    assert head["best_single"] == set()
    for name in readers:
        assert head[name] == {frozen}, name

    sens = _reads(monkeypatch, man, d["mats"]["sensitivity"], "sensitivity", ctx)
    assert sens["best_single"] == set()
    for name in readers:
        assert sens[name] and frozen not in sens[name], name

    dev = _reads(monkeypatch, man, d["mats"]["headline"], s7_run.DEV_REFIT, ctx)
    for name in readers:
        assert dev[name] and frozen not in dev[name], name


@pytest.mark.skipif(not HAVE_MANIFEST, reason="manifest not written yet")
def test_a_changed_fingerprint_or_a_wrong_population_is_refused():
    from router.experiments.s4_v1 import inputs
    from router.experiments.s5_e2 import context
    d = inputs()
    ctx = context(d, 0)
    head, sens = d["mats"]["headline"], d["mats"]["sensitivity"]
    for key in s7_run.PREDICTOR_KEYS:
        man = _mechanics_manifest()
        man["cell_predictor"][key] = "changed"
        with pytest.raises(s7_run.ManifestMismatch, match=key):
            s7_run.candidates(man, head, ctx, 0, population="headline")
        s7_run.candidates(man, sens, ctx, 0, population="sensitivity")   # refit: not read
    man = _mechanics_manifest(sensitivity=s7_run.FROZEN)
    with pytest.raises(s7_run.ManifestMismatch, match="not the frozen predictor's"):
        s7_run.candidates(man, sens, ctx, 0, population="sensitivity")
    with pytest.raises(s7_run.ManifestMismatch, match="by_population"):
        s7_run.candidates(_mechanics_manifest(), head, ctx, 0, population="filtered")
    with pytest.raises(s7_run.ManifestMismatch, match="mode"):
        s7_run.candidates(_mechanics_manifest(headline="refit"), head, ctx, 0, population="headline")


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
    # the cell predictor per population (spec change log 2026-11-30): frozen exactly where every
    # cell of the view is one of the predictor's cells, refit per training fold elsewhere
    from router.baselines.common import true_cells
    from router.data.audit import build_views, load_release
    cp = man["cell_predictor"]
    assert "s7_use" not in cp
    by_pop = cp["by_population"]
    assert sorted(by_pop) == ["all_eligible", "headline", "sensitivity"]
    views = build_views(load_release())
    for pop, e in by_pop.items():
        outside = sorted(set(true_cells(views[pop])) - set(cp["cells"]))
        assert e["cells_outside_predictor"] == outside
        assert e["mode"] == (s7_run.REFIT if outside else s7_run.FROZEN)
        assert e["uses"] and e["r10_view"]
    assert by_pop["headline"]["mode"] == s7_run.FROZEN
    assert by_pop["sensitivity"]["mode"] == by_pop["all_eligible"]["mode"] == s7_run.REFIT
    assert by_pop["all_eligible"]["r10_view"] == "all_tasks"
    stated = (REPO / "docs/research/S7_frozen.md").read_text()
    assert hashlib.sha256(raw).hexdigest() in stated
