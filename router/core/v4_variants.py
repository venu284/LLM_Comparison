"""S5.5 candidates built on router v4 (docs/research/S5_5_spec.md §2.3, §2.4, §9.2, §9.3).

`RouterV4Uacc` (`router_v4_uacc`, I3; outside C2): escalate base plus an accept-on-UNKNOWN classifier.
- **The accept classifier.** Rows are every (training task, model) cell whose verdict is UNKNOWN. The
  label is that cell's S0.1 success (training truth, O1). The features are the group, a `model=<m>`
  token and the task text, as TF-IDF (`rescue.RescueClassifier` with `model=<m>` as its history
  token). No rung history, so the rows do not depend on a ladder. Out-of-fold predictions use inner
  folds grouped by problem; Platt calibration is fitted on them.
- **The accept threshold.** t_acc* is the lowest value in `T_ACC` (then "never") whose
  out-of-fold acceptance loss is at most `max_loss` points. The loss is measured against the same
  ladder walked with escalate on every UNKNOWN and no give-up. For each t_acc the ladders are rebuilt
  with q = the shrunk frequency of (PASS or accepted UNKNOWN).
- **The rescue classifier and the joint budget.** The rescue classifier is fitted on the uacc walks
  with the remaining budget `max_loss - loss_acc`, so the two losses together stay within
  `max_loss` (the joint budget of 2.0 points).
- **At decision time,** on the ladder: an UNKNOWN with a later rung is accepted when the calibrated
  P(success) >= t_acc*. Otherwise the rescue classifier decides, as v4.

`RouterV4Pool` (`router_v4_pool`, I4 (b); both modes): router v4 with only the rescue classifier and
its threshold changed. The classifier is trained on the decision rows of the all-eligible development
pool's training tasks (scored problems excluded through `ctx.exclude_problems`). Those rows come from
walks along the pool's own per-group ladders (v4's ladder rule on the pool's training rows).
Calibration and the threshold:
- out-of-fold predictions over inner folds grouped by problem over the pool, so no row is predicted
  by a classifier that saw its problem;
- Platt calibration on the pool's out-of-fold rows;
- t on the headline training walks' calibrated out-of-fold predictions (loss in headline points).

The ladders used for routing, the table and Rule A are router v4's.

Nothing here reads a scored task's score, cost or truth; the S2 garbage, true-label and shuffled-label
tests cover both (tests/router/test_core_v4_variants.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from router.baselines.common import ACCEPT, ESCALATE, OUR_DEFINITION, Context, true_cells
from router.core.difficulty import grouped_folds
from router.core.policy import DEFAULT_MARGIN, RouterV1
from router.core.rescue import (MAX_LOSS, Platt, Rescue, RescueClassifier, choose_t, decision_rows,
                                fit_rescue)
from router.core.v4 import (LADDER, RouterV4, _V4Router, build_ladders, table_inputs, walk_all)
from router.data.schema import OutcomeMatrix
from router.sim.stream import Accept
from router.sim.verifier import PASS, UNKNOWN

T_ACC = tuple(round(0.05 * i, 2) for i in range(1, 20)) + (0.99,)
NEVER = 1.0 + 1e-9
ACCEPT_LOSS_TOL = 1e-12


def _oof(rows: pd.DataFrame, fold_of_row: np.ndarray, texts: pd.Series, groups: pd.Series,
         extra: dict | None = None) -> tuple[pd.Series, dict]:
    """Out-of-fold raw predictions of `RescueClassifier` on `rows`, one classifier per fold fitted
    on the other folds' rows. `extra` maps a name to (rows, folds) predicted by the same per-fold
    classifiers (rows that are not training rows)."""
    oof = pd.Series(np.nan, index=rows.index)
    ext = {k: pd.Series(np.nan, index=r.index) for k, (r, _) in (extra or {}).items()}
    folds = sorted(set(fold_of_row.tolist()) | {f for _, (_, ff) in (extra or {}).items()
                                                 for f in ff.tolist()})
    for f in folds:
        tr = rows[fold_of_row != f]
        te = rows[fold_of_row == f]
        need = len(te) or any((ff == f).any() for _, (_, ff) in (extra or {}).items())
        if not need:
            continue
        clf = RescueClassifier().fit(tr, texts, groups)
        if len(te):
            oof.loc[te.index] = clf.predict(te, texts, groups)
        for k, (r, ff) in (extra or {}).items():
            sel = r[ff == f]
            if len(sel):
                ext[k].loc[sel.index] = clf.predict(sel, texts, groups)
    return oof, ext


# ---------------------------------------------------------------------------- router_v4_uacc
@dataclass
class AcceptModel:
    clf: RescueClassifier
    platt: Platt
    t_acc: float

    def p(self, task_key, model: str, text, group) -> float:
        row = pd.DataFrame([{"task_id": task_key, "j": 0, "history": f"model={model}", "y": 0}])
        return float(self.platt(self.clf.predict(row, pd.Series({task_key: text}),
                                                 pd.Series({task_key: group})))[0])


def accept_rows(verdict: pd.DataFrame, ok: pd.DataFrame, models) -> pd.DataFrame:
    """One row per training cell whose verdict is UNKNOWN: task, model token, S0.1 success."""
    rows = []
    for t in verdict.index:
        for m in models:
            if verdict.at[t, m] == UNKNOWN:
                rows.append({"task_id": t, "j": 0, "history": f"model={m}", "model": m,
                             "y": int(bool(ok.at[t, m]))})
    return pd.DataFrame(rows, columns=["task_id", "j", "history", "model", "y"])


def uacc_verdicts(verdict: pd.DataFrame, accepted: pd.DataFrame) -> pd.DataFrame:
    """Verdicts with every accepted UNKNOWN cell read as a stop (PASS) for the walk. Only the rung
    the walk ends on can carry it, so no decision row's history contains it."""
    return verdict.mask(accepted, PASS)


def success_rate(walks: dict) -> float:
    return 100.0 * float(np.mean([w.full()[0] for w in walks.values()])) if walks else 0.0


@dataclass
class RouterV4Uacc(RouterV4):
    """`router_v4_uacc` (escalate base; S5.5 spec §9.2)."""
    mode: str = ESCALATE

    def __post_init__(self):
        if self.mode != ESCALATE:
            raise ValueError("router_v4_uacc has an escalate base (S5.5 spec §9.2)")

    @property
    def name(self) -> str:
        base = "router_v4_uacc" + ("_ladder" if self.force_ladder else "")
        if self.margin != DEFAULT_MARGIN:
            base += f"_m{self.margin:g}"
        if self.max_loss != MAX_LOSS:
            base += f"_L{self.max_loss:g}"
        return base

    @property
    def definition(self) -> str:
        forced = "; the ladder forced in every multi-rung group" if self.force_ladder else ""
        return (f"{OUR_DEFINITION}: S5.5 spec §9.2; v4 (escalate) with UNKNOWN accepted when the "
                f"calibrated P(success) >= t_acc, joint loss budget {self.max_loss:g} points, "
                f"margin {self.margin:g}{forced}")

    def fit(self, train: OutcomeMatrix, ctx: Context):
        v = RouterV1(mode=ESCALATE, margin=self.margin).fit_parts(train, ctx)
        groups, verdict, ok, cost = table_inputs(train, ctx)
        problems = ctx.problem_of.reindex(list(train.tasks))
        inner = pd.Series(grouped_folds(problems.tolist()), index=train.tasks)
        # 1. the accept classifier: out of fold, Platt, final fit
        rows = accept_rows(verdict, ok, train.models)
        fold_of_row = inner.reindex(rows.task_id).to_numpy()
        raw, _ = _oof(rows, fold_of_row, ctx.content, groups)
        platt = Platt().fit(raw.to_numpy(), rows.y.to_numpy())
        p_oof = platt(raw.to_numpy()) if len(rows) else np.zeros(0)
        clf = RescueClassifier().fit(rows, ctx.content, groups)
        # 2. t_acc: the lowest threshold whose loss against the escalate walk is within budget
        p_cell = pd.DataFrame(np.nan, index=verdict.index, columns=verdict.columns)
        for (t, m), p in zip(zip(rows.task_id, rows.model), p_oof):
            p_cell.at[t, m] = p
        is_unknown = verdict == UNKNOWN
        chosen = None
        trace = []
        for t_acc in T_ACC + (NEVER,):
            accepted = is_unknown & (p_cell >= t_acc).fillna(False)
            stopv = (verdict == PASS) | accepted
            ladders, kq, n = build_ladders(train, v, groups, cost, stopv)
            esc = walk_all(train, ladders, groups, verdict, cost, ok, False)
            uac = walk_all(train, ladders, groups, uacc_verdicts(verdict, accepted), cost, ok, False)
            loss = success_rate(esc) - success_rate(uac)
            trace.append({"t_acc": t_acc, "loss": round(loss, 9),
                          "n_accepted_stops": int(sum(1 for t, w in uac.items()
                                                      if w.stop_at >= 0 and w.stop_at < len(w.models) - 1
                                                      and verdict.at[t, w.models[w.stop_at]] == UNKNOWN))})
            if loss <= self.max_loss + ACCEPT_LOSS_TOL:
                chosen = (t_acc, loss, ladders, kq, n, uac)
                break
        t_acc, loss_acc, ladders, kq, n, walks = chosen
        # 3. the rescue classifier on the uacc walks, with the remaining budget
        rescue = fit_rescue(walks, inner, ctx.content, groups, max(self.max_loss - loss_acc, 0.0))
        drows = decision_rows(walks)
        pr = rescue.platt(rescue.oof.to_numpy()) if len(drows) else np.zeros(0)
        stop = {(r.task_id, r.j): bool(p < rescue.t) for r, p in zip(drows.itertuples(), pr)}
        self._accept = AcceptModel(clf, platt, float(t_acc))
        router = self._assemble(v, train, groups, ladders, walks, drows, stop, rescue, kq, n, False)
        fam = train.family.astype(str)
        router.chosen.update({
            "t_acc": None if t_acc == NEVER else float(t_acc), "t_acc_never": t_acc == NEVER,
            "loss_acc": round(float(loss_acc), 9),
            "rescue_budget": round(float(max(self.max_loss - loss_acc, 0.0)), 9),
            "accept_rows": int(len(rows)), "accept_positives": int(rows.y.sum()),
            "accept_rows_by_family": {k: int(x) for k, x in
                                      fam.reindex(rows.task_id).value_counts().sort_index().items()},
            "accept_positives_by_family": {k: int(x) for k, x in
                                           fam.reindex(rows.task_id)[rows.y.to_numpy() == 1]
                                           .value_counts().sort_index().items()},
            "platt_accept": [round(platt.a, 6), round(platt.c, 6)],
            "t_acc_trace": trace, "n_accept_scored": 0})
        return router

    def _router(self, v, table, ladders, rescue, accept):
        return _UaccRouter(v, table, ladders, rescue, accept, self._accept)


class _UaccRouter(_V4Router):
    def __init__(self, v, table, ladders, rescue, accept, model: AcceptModel):
        super().__init__(v, table, ladders, rescue, accept)
        self.accept_model = model

    def decide(self, task, available, history):
        if self._cur is None or self._cur[0] != task.key:
            self._cur = (task.key, *self._plan(task))
        _, g, pol = self._cur
        if pol == LADDER and history:
            rungs = [x for x in self.ladders[g] if x in available]
            last = history[-1]
            if last.verdict == UNKNOWN and len(history) < len(rungs):
                p = self.accept_model.p(task.key, last.model, task.content_text, g)
                if p >= self.accept_model.t_acc:
                    self.chosen["n_accept_scored"] += 1
                    return Accept()
        return super().decide(task, available, history)


# ---------------------------------------------------------------------------- router_v4_pool
@dataclass
class RouterV4Pool(RouterV4):
    """`router_v4_pool` (S5.5 spec §9.3). `pool` is the all-eligible development population
    (complete case, X13 record); its training rows are those whose problem is not excluded."""
    pool: OutcomeMatrix | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.force_ladder:
            raise ValueError("router_v4_pool has no forced-ladder variant")

    @property
    def name(self) -> str:
        return super().name.replace("router_v4", "router_v4_pool", 1)

    @property
    def definition(self) -> str:
        return (f"{OUR_DEFINITION}: S5.5 spec §9.3; v4 ({self.mode}) with the rescue classifier "
                f"trained on the all-eligible development pool's training rows, margin "
                f"{self.margin:g}, L = {self.max_loss:g}")

    def pool_training(self, ctx: Context) -> OutcomeMatrix:
        if self.pool is None:
            raise ValueError("router_v4_pool needs its pool")
        prob = ctx.problem_of.reindex(list(self.pool.tasks))
        if prob.isna().any():
            raise KeyError("a pool task has no problem id")
        keep = [t for t, p in zip(self.pool.tasks, prob) if p not in ctx.exclude_problems]
        return self.pool.subset(keep)

    def _fit_rescue(self, train, ctx, walks, groups):
        accept = self.mode == ACCEPT
        pt = self.pool_training(ctx)
        pv = RouterV1(mode=self.mode, margin=self.margin).fit_parts(pt, ctx, predictor=False)
        pg, pverdict, pok, pcost = table_inputs(pt, ctx)
        pstop = (pverdict == PASS) | ((pverdict == UNKNOWN) if accept else False)
        pladders, _, _ = build_ladders(pt, pv, pg, pcost, pstop)
        pwalks = walk_all(pt, pladders, pg, pverdict, pcost, pok, accept)
        prows = decision_rows(pwalks)
        hrows = decision_rows(walks)
        pprob = ctx.problem_of.reindex(list(pt.tasks))
        fold_of_problem = dict(zip(pprob, grouped_folds(pprob.tolist())))
        hprob = ctx.problem_of.reindex(hrows.task_id)
        if not hprob.isin(list(fold_of_problem)).all():
            raise ValueError("a headline training problem is not in the pool's training rows")
        pfold = ctx.problem_of.reindex(prows.task_id).map(fold_of_problem).to_numpy()
        hfold = hprob.map(fold_of_problem).to_numpy()
        allg = pd.concat([pg, groups[~groups.index.isin(pg.index)]])
        raw_p, ext = _oof(prows, pfold, ctx.content, allg, {"h": (hrows, hfold)})
        platt = Platt().fit(raw_p.to_numpy(), prows.y.to_numpy())
        raw_h = ext["h"]
        ph = platt(raw_h.to_numpy()) if len(hrows) else np.zeros(0)
        t = choose_t(walks, hrows, ph, self.max_loss)
        clf = RescueClassifier().fit(prows, ctx.content, allg)
        rescue = Rescue(clf, platt, t, raw_h)
        stop = {(r.task_id, r.j): bool(p < t) for r, p in zip(hrows.itertuples(), ph)}
        self._pool_record = {"pool_train_tasks": int(len(pt)), "pool_rows": int(len(prows)),
                             "pool_positives": int(prows.y.sum()), "headline_rows": int(len(hrows)),
                             "headline_positives": int(hrows.y.sum()),
                             "platt": [round(platt.a, 6), round(platt.c, 6)],
                             "pool_problems_excluded": int(len(set(self.pool.tasks)) - len(pt))}
        return rescue, hrows, stop

    def fit(self, train: OutcomeMatrix, ctx: Context):
        router = super().fit(train, ctx)
        router.chosen.update(self._pool_record)
        return router


__all__ = ["RouterV4Uacc", "RouterV4Pool", "T_ACC", "NEVER", "accept_rows", "uacc_verdicts"]
