"""The S7 entry point (docs/research/S5_5_spec.md §7, §9.7): everything S7.1 needs is read from the
freeze manifest `router/experiments/s7_frozen.json` and nothing else. The JSON names:
- list (a);
- the selection rule (module, function, file sha256);
- the references;
- the settings;
- the cell predictor's fingerprint;
- the embedding's pin.

Two modes share the same builders:
- **Dev mode** (`dev_dry_run`, used by `s5_5_dryrun`): `stats.cross_fit(dev=True)` on development
  tasks. The evaluation population is refused whatever is passed.
- **S7 mode** (`run_s71`): only after `verify(tag)` passes. The check is that the tag resolves to a
  commit C, the manifest at C has the loaded file's sha256, C is the last commit that changed the
  manifest, `selection.py` has the manifest's sha256, and the cell predictor and MiniLM match their
  pins. Then `cross_fit(frozen=True, tag=tag)`, which also refuses evaluation tasks without a tag
  that exists.

Nothing here is run on the evaluation population in S5.5.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pandas as pd

from router.baselines import embeddings
from router.baselines.common import Context
from router.baselines.lookup import CellBest
from router.baselines.static import BestSingle
from router.core.knn_residual import RouterV1KNN
from router.core.policy import RouterV1
from router.core.v4 import RouterV4
from router.core.v4_variants import RouterV4Pool, RouterV4Uacc
from router.settings import REPO_ROOT
from router.sim import metrics, stats
from router.sim.stream import ReplayView, replay

MANIFEST_REL = "router/experiments/s7_frozen.json"
MANIFEST = REPO_ROOT / MANIFEST_REL
CONSTRUCTORS = {"RouterV1": RouterV1, "RouterV4": RouterV4, "RouterV4Uacc": RouterV4Uacc,
                "RouterV4Pool": RouterV4Pool, "RouterV1KNN": RouterV1KNN}
REFERENCE_CONSTRUCTORS = {"BestSingle": BestSingle, "CellBest": CellBest}


class ManifestMismatch(RuntimeError):
    """The manifest, the tag or a pinned file does not match (S5.5 spec §9.7)."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load(path: Path | None = None) -> tuple[dict, bytes]:
    raw = Path(path or MANIFEST).read_bytes()
    return json.loads(raw), raw


# ------------------------------------------------------------------------------- builders
def build(entry: dict, pool=None):
    """One policy from a manifest entry: {name, constructor, params}. The built name must equal the
    entry's name."""
    cls = CONSTRUCTORS[entry["constructor"]]
    kw = dict(entry.get("params", {}))
    if cls is RouterV4Pool:
        kw["pool"] = pool
    p = cls(**kw)
    if p.name != entry["name"]:
        raise ManifestMismatch(f"entry {entry['name']!r} builds {p.name!r}")
    return p


def list_a(manifest: dict, pool=None) -> list:
    return [build(e, pool) for e in manifest["list_a"]]


def references(manifest: dict) -> list:
    out = []
    for e in manifest["selection_rule"]["references"]:
        r = REFERENCE_CONSTRUCTORS[e["constructor"]](*e.get("args", []))
        if r.name != e["name"]:
            raise ManifestMismatch(f"reference {e['name']!r} builds {r.name!r}")
        out.append(r)
    return out


def selection_rule(manifest: dict):
    sr = manifest["selection_rule"]
    mod = importlib.import_module(sr["module"])
    return getattr(mod, sr["factory"])([e["name"] for e in manifest["list_a"]])


class FrozenCandidate:
    """`stats.cross_fit`'s candidate for one policy on one population: `fit(train_tasks)` fits on
    those tasks with every other problem of the population excluded, and `score(tasks)` replays the
    fitted router on them (S0.1 acceptance, S0.2 cost)."""

    def __init__(self, policy, m, ctx: Context, seed: int):
        self.policy, self.m, self.ctx, self.seed = policy, m, ctx, seed
        self.name = policy.name
        self._probs = ctx.problem_of.reindex(list(m.tasks))

    def fit(self, train_tasks):
        train_tasks = list(train_tasks)
        held = set(self._probs[~self._probs.index.isin(train_tasks)])
        fctx = replace(self.ctx.for_fold(held), seed=self.seed)
        router = self.policy.fit(self.m.subset(train_tasks), fctx)
        cand = self

        class Fitted:
            def score(self, tasks):
                test = cand.m.subset(list(tasks))
                content = None if cand.ctx.content is None else cand.ctx.content.reindex(test.tasks)
                res = replay(router, ReplayView.from_matrix(test, content), cand.ctx.verifier,
                             seed=cand.seed)
                o = metrics.task_outcomes(res, test)
                return o[["accepted", "cost_usd", "action", "final_model", "n_calls"]]
        return Fitted()


def candidates(manifest: dict, m, ctx: Context, seed: int, pool=None) -> tuple[list, list]:
    return ([FrozenCandidate(p, m, ctx, seed) for p in list_a(manifest, pool)],
            [FrozenCandidate(r, m, ctx, seed) for r in references(manifest)])


def dev_dry_run(manifest: dict, m, ctx: Context, seed: int, pool=None) -> stats.CrossFitResult:
    """S7.1 on development tasks: development folds stand in for the outer folds."""
    cands, refs = candidates(manifest, m, ctx, seed, pool)
    return stats.cross_fit(list(m.tasks), cands, selection_rule(manifest), seed=seed,
                           references=refs, dev=True)


# ---------------------------------------------------------------------------- verification
def _git(*args) -> str:
    r = subprocess.run(["/usr/bin/git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise ManifestMismatch(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def _git_bytes(*args) -> bytes:
    r = subprocess.run(["/usr/bin/git", *args], cwd=REPO_ROOT, capture_output=True)
    if r.returncode != 0:
        raise ManifestMismatch(f"git {' '.join(args)} failed")
    return r.stdout


def cell_predictor_fingerprint() -> dict:
    """The S2.5 frozen predictor (CLAIMS O3), rebuilt from its training set: the training record's
    sha256 (as `s2_baselines.predictor_report`), its settings, the sklearn version and the sha256 of
    its predicted probabilities on its training texts, rounded to 1e-9. It is never pickled."""
    import sklearn

    from router.baselines.cells import CellPredictor
    from router.baselines.common import true_cells
    from router.data.prompts import join
    from router.experiments.s2_baselines import population
    _, hd, ed, _, _ = population()
    content = join(sorted(set(ed.tasks) | set(hd.tasks)))
    cells = true_cells(hd)
    th = content.reindex(hd.tasks)
    rec = "\n".join(f"{t}\t{c}\t{hashlib.sha256(x.encode()).hexdigest()}"
                    for t, c, x in sorted(zip(hd.tasks, cells, th)))
    pred = CellPredictor(th.tolist(), cells.tolist())
    proba = pred._clf.predict_proba(th.tolist()).round(9)
    payload = json.dumps({"classes": [str(c) for c in pred._clf.classes_],
                          "tasks": list(hd.tasks), "proba": proba.tolist()}, sort_keys=True)
    return {"training_record_sha256": hashlib.sha256(rec.encode()).hexdigest(),
            "n_train": pred.n_train, "cells": pred.cells, "field": "content_text",
            "settings": "P0.6 make_classifier: TF-IDF word 1-2 + char_wb 2-5, "
                        "LogisticRegression C=10, random_state 0",
            "sklearn_version": sklearn.__version__,
            "fit_sha256": sha256_bytes(payload.encode())}


def verify(tag: str, manifest: dict, raw: bytes, *, check_predictor: bool = True) -> str:
    """The checks of §9.7; returns the tagged commit. Any mismatch raises `ManifestMismatch`."""
    if not tag:
        raise ManifestMismatch("S7 needs the reviewer's tag")
    commit = _git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}").strip()
    if not commit:
        raise ManifestMismatch(f"tag {tag!r} does not resolve")
    tagged = _git_bytes("show", f"{commit}:{MANIFEST_REL}")
    if sha256_bytes(tagged) != sha256_bytes(raw):
        raise ManifestMismatch("the manifest at the tag differs from the loaded manifest")
    last = _git("log", "-1", "--format=%H", commit, "--", MANIFEST_REL).strip()
    if last != commit:
        raise ManifestMismatch(f"the tag points at {commit}, not at the manifest's commit {last}")
    sr = manifest["selection_rule"]
    src = (REPO_ROOT / sr["path"]).read_bytes()
    if sha256_bytes(src) != sr["sha256"]:
        raise ManifestMismatch("selection rule file differs from the manifest's sha256")
    emb = manifest["embedding"]
    if emb["revision"] != embeddings.MINILM_REVISION or emb["files_sha256"] != embeddings.MINILM_SHA256:
        raise ManifestMismatch("the embedding pin differs from the manifest")
    embeddings.verify()
    if check_predictor:
        got = cell_predictor_fingerprint()
        want = manifest["cell_predictor"]
        for k in ("training_record_sha256", "fit_sha256", "sklearn_version"):
            if got[k] != want[k]:
                raise ManifestMismatch(f"cell predictor {k}: {got[k]} != {want[k]}")
    return commit


def run_s71(tag: str, path: Path | None = None):
    """S7.1 on the evaluation population (not run in S5.5). Refuses unless `verify(tag)` passes;
    `cross_fit` then refuses evaluation tasks unless the tag exists."""
    manifest, raw = load(path)
    verify(tag, manifest, raw)
    raise NotImplementedError("S7.1 is run in S7, after the reviewer tags the manifest commit")


__all__ = ["load", "build", "list_a", "references", "selection_rule", "candidates", "dev_dry_run",
           "verify", "run_s71", "cell_predictor_fingerprint", "ManifestMismatch", "FrozenCandidate"]
