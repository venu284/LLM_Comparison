"""Router v4: router v1's table plus the cheap-first ladder with the stop-or-escalate (rescue)
classifier (plan §2 item 5; S5 spec §3 and §12.2; rulings V3 (a), V4 (a), V5 (a); S4 spec §6.3;
P11, P12; CLAIMS S0.13, O19).

Fitted on the training folds (all models known; the onboarding layer is not part of checkpoint 2):
1. v1's parts in the same mode (`RouterV1(mode, margin).fit_parts`): the menu (direct dispatch to
   each model, then the fixed two-rung cascade), the shrunk per-group table, kappa, the group
   predictor and the pool row.
2. Per training group (the true S1.1 family), the cheap-first ladder (`policy.cheap_first_ladder`):
   target = the direct model with the highest shrunk acceptance (`lookup.best_direct`, ties to the
   cheaper); c_i = the group's mean cost of model i plus `ctx.verifier_usd` times the share of i's
   cells in the group where the verifier ran; q_i = the group's frequency of a PASS verdict for i
   (plus UNKNOWN in accept mode), shrunk toward the pool like v1's table with its own ANOVA kappa.
   Every rung is verified; the last rung's output is accepted whatever its verdict.
3. The rescue classifier (`rescue.fit_rescue`) on the walks of the training tasks along their own
   group's ladder: inner folds grouped by problem (`difficulty.grouped_folds`), the group feature the
   true family on training rows (the predicted group at decision time), Platt calibration, and t
   for an acceptance loss of at most `max_loss` points (L = 2.0, P11).
4. The ladder is one more menu candidate (S5 spec §12.2, a reading for the reviewer): its training
   acceptance and cost per task follow the walk with the calibrated out-of-fold give-up decisions;
   per group it is shrunk with v1's kappa toward its pool value (the mean of every training task's
   outcome under its own group's ladder). Rule A with v1's margin chooses among v1's menu and the
   ladder, so v4 equals v1 in every group where the ladder is not chosen.

`force_ladder=True` (`router_v4_ladder`, S5 spec §13.1, the checkpoint 2 review): the same fit, but
every group whose ladder has two or more rungs takes its ladder whatever Rule A chose; single-rung
groups and the pool row keep v4's choice. `_V4Router.give_up_rule` is a hook for the E2 references
(§13.2) and is never set on a router version.

At decision time: the predicted group's choice (the pool row for a task with no text or an unknown
group); on the ladder, after a rung that does not end the task (FAIL, or UNKNOWN under escalate)
with a later rung left, give up when the calibrated P(a later rung passes | history) < t. No budget
cap (P12). Nothing here fits an item parameter (`guards.NOT_ITEM_FITS`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from router.baselines.common import (ACCEPT, ESCALATE, MODES, OUR_DEFINITION, Context, Policy,
                                     success, true_cells, verdicts)
from router.core import lookup as L
from router.core.difficulty import grouped_folds
from router.core.policy import DEFAULT_MARGIN, RouterV1, cheap_first_ladder
from router.core.rescue import MAX_LOSS, Walk, decision_rows, fit_rescue
from router.data.schema import OutcomeMatrix
from router.sim.stream import GIVE_UP, Accept, Call
from router.sim.verifier import PASS, UNKNOWN

LADDER = "ladder"


def walk_outcome(w: Walk, stop: dict, t) -> tuple[float, float]:
    """(accepted, cost) of one task's walk when it gives up at its first decision point j with
    stop[(t, j)] True."""
    for j in range(max(w.stop_at, 0)):
        if stop.get((t, j), False):
            return w.stopped_at(j)
    return w.full()


@dataclass
class RouterV4:
    mode: str = ESCALATE
    margin: float = DEFAULT_MARGIN
    max_loss: float = MAX_LOSS
    force_ladder: bool = False       # router_v4_ladder (S5 spec §13.1)
    learned: bool = True
    more_information: tuple = ()

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(self.mode)

    @property
    def name(self) -> str:
        base = ("router_v4" + ("_ladder" if self.force_ladder else "")
                + ("_accept" if self.mode == ACCEPT else ""))
        if self.margin != DEFAULT_MARGIN:
            base += f"_m{self.margin:g}"
        if self.max_loss != MAX_LOSS:
            base += f"_L{self.max_loss:g}"
        return base

    @property
    def definition(self) -> str:
        forced = ("; the ladder forced in every group whose ladder has two or more rungs (§13.1)"
                  if self.force_ladder else "")
        return (f"{OUR_DEFINITION}: S5 spec §3, §12.2; v1's table plus the cheap-first ladder with "
                f"the rescue classifier, no-signal cells {self.mode}d, margin {self.margin:g}, "
                f"L = {self.max_loss:g}{forced}")

    def fit(self, train: OutcomeMatrix, ctx: Context):
        v = RouterV1(mode=self.mode, margin=self.margin).fit_parts(train, ctx)
        accept = self.mode == ACCEPT
        groups, verdict, ok, cost = table_inputs(train, ctx)
        stopv = (verdict == PASS) | ((verdict == UNKNOWN) if accept else False)
        ladders, kq, n = build_ladders(train, v, groups, cost, stopv)
        walks = walk_all(train, ladders, groups, verdict, cost, ok, accept)
        rescue, rows, stop = self._fit_rescue(train, ctx, walks, groups)
        return self._assemble(v, train, groups, ladders, walks, rows, stop, rescue, kq, n, accept)

    def _fit_rescue(self, train, ctx, walks, groups):
        """The rescue classifier on the training walks (S4 spec §6.3) and its out-of-fold give-up
        decisions on the training decision rows."""
        problems = ctx.problem_of.reindex(list(train.tasks))
        inner = pd.Series(grouped_folds(problems.tolist()), index=train.tasks)
        rescue = fit_rescue(walks, inner, ctx.content, groups, self.max_loss)
        rows = decision_rows(walks)
        p_oof = rescue.platt(rescue.oof.to_numpy()) if len(rows) else np.zeros(0)
        stop = {(r.task_id, r.j): bool(p < rescue.t) for r, p in zip(rows.itertuples(), p_oof)}
        return rescue, rows, stop

    def _router(self, v, table, ladders, rescue, accept):
        return _V4Router(v, table, ladders, rescue, accept)

    def _assemble(self, v, train, groups, ladders, walks, rows, stop, rescue, kq, n, accept):
        """The ladder as one more menu candidate (S5 spec §12.2), Rule A with v1's margin, and the
        fitted router with its record."""
        A = np.zeros((len(train), 1))
        C = np.zeros((len(train), 1))
        for x, t in enumerate(train.tasks):
            A[x, 0], C[x, 0] = walk_outcome(walks[t], stop, t)
        Sl, _ = L.group_counts(groups.to_numpy(), A, v.names)
        Cl, _ = L.group_counts(groups.to_numpy(), C, v.names)
        a_lad, _ = L.shrink(Sl, n, v.kappa)
        c_lad = Cl / np.maximum(n, 1)[:, None]
        table, chosen_ladder = {}, {}
        for i, g in enumerate(v.names):
            a = np.concatenate([v.a_hat[i], a_lad[i]])
            c = np.concatenate([v.cost[i], c_lad[i]])
            j = L.choose(a, c, v.n_direct, v.margin)
            table[g] = LADDER if j == len(v.pols) else v.pols[j]
            if self.force_ladder and len(ladders[g]) >= 2:
                table[g] = LADDER
            chosen_ladder[g] = table[g] == LADDER
        router = self._router(v, table, ladders, rescue, accept)
        router.table = {g: (f"ladder:{'>'.join(ladders[g])}" if p == LADDER else p.name)
                        for g, p in table.items()}
        router.fallback = v.pool_policy().name
        router.chosen = {**v.record(), "mode": self.mode, "t": float(rescue.t),
                         "kappa_q": None if math.isinf(kq) else round(float(kq), 6),
                         "ladders": {g: list(l) for g, l in ladders.items()},
                         "ladder_chosen": chosen_ladder,
                         "ladder_train_acceptance": {g: round(float(a_lad[i, 0]), 6)
                                                     for i, g in enumerate(v.names)},
                         "n_decision_rows": int(len(rows)),
                         "n_train_give_up": int(sum(stop.values())),
                         "give_up": {}}
        return router


def table_inputs(train: OutcomeMatrix, ctx: Context):
    """(groups, verdicts, S0.1 success, verified cost) of the training cells."""
    groups = true_cells(train)
    verdict, ran = verdicts(train, ctx.verifier)
    ok = success(train)
    cost = train.cost + ctx.verifier_usd * ran.astype(float)      # a verified rung's cost
    return groups, verdict, ok, cost


def build_ladders(train: OutcomeMatrix, v, groups: pd.Series, cost: pd.DataFrame,
                  stopv: pd.DataFrame):
    """Per training group, the cheap-first ladder to the best direct model, with q the group's
    shrunk frequency of `stopv` (the ladder stopping at that rung) and c the verified mean cost.
    Returns (ladders, kappa_q, group sizes n)."""
    S, n = L.group_counts(groups.to_numpy(), stopv.to_numpy(float), v.names)
    kq = L.kappa_from_rho(L.anova_rho(S, n))
    q_hat, _ = L.shrink(S, n, kq)
    Cg, _ = L.group_counts(groups.to_numpy(), cost.to_numpy(float), v.names)
    c_g = Cg / np.maximum(n, 1)[:, None]
    ladders = {}
    for i, g in enumerate(v.names):
        k = L.best_direct(v.a_hat[i], v.cost[i], v.n_direct)
        target = train.models[k]
        cands = [(mod, float(c_g[i, j]), float(q_hat[i, j]))
                 for j, mod in enumerate(train.models) if mod != target]
        ladders[g] = cheap_first_ladder((target, float(c_g[i, k])), cands)
    return ladders, kq, n


def walk_all(train: OutcomeMatrix, ladders: dict, groups: pd.Series, verdict: pd.DataFrame,
             cost: pd.DataFrame, ok: pd.DataFrame, accept: bool) -> dict:
    """Every training task's walk along its own group's ladder (available rungs only)."""
    walks = {}
    av = train.available.astype(bool)
    for t in train.tasks:
        lad = [mod for mod in ladders[groups[t]] if av.at[t, mod]]
        walks[t] = Walk.walk(lad, verdict.loc[t].to_dict(), cost.loc[t].to_dict(),
                             ok.loc[t].to_dict(), on_unknown_accept=accept)
    return walks


class _V4Router:
    def __init__(self, v, table, ladders, rescue, accept: bool):
        self.v, self.table_, self.ladders, self.rescue, self.accept = v, table, ladders, rescue, accept
        self.pool = v.pool_policy()
        self.more_information = ()
        self._cur = None
        # Reference hook (S5 spec §13.2): when set, `give_up_rule(task_key, later_rungs)` replaces
        # the classifier's decision at a decision point. Never set on a router version.
        self.give_up_rule = None

    def _plan(self, task):
        g = self.v.read(task)
        p = self.table_.get(g, self.pool)
        return g, p

    def decide(self, task, available, history):
        if self._cur is None or self._cur[0] != task.key:
            self._cur = (task.key, *self._plan(task))
        _, g, pol = self._cur
        if pol != LADDER:
            return _plan_decide(pol, available, history)
        rungs = [x for x in self.ladders[g] if x in available]
        if not rungs:
            return Accept() if history else GIVE_UP
        if not history:
            return Call(rungs[0], verify=True)
        last = history[-1]
        ends = last.verdict == PASS or (self.accept and last.verdict == UNKNOWN)
        if ends or len(history) == len(rungs):
            return Accept()
        if self.give_up_rule is not None:
            if self.give_up_rule(task.key, rungs[len(history):]):
                self.chosen["give_up"][task.key] = {"group": g, "after": len(history), "p": None}
                return GIVE_UP
            return Call(rungs[len(history)], verify=True)
        hist = " ".join(f"{h.model}:{h.verdict}" for h in history)
        row = pd.DataFrame([{"task_id": task.key, "j": len(history) - 1, "history": hist, "y": 0}])
        texts = pd.Series({task.key: task.content_text})
        p = float(self.rescue.predict(row, texts, pd.Series({task.key: g}))[0])
        if p < self.rescue.t:
            self.chosen["give_up"][task.key] = {"group": g, "after": len(history), "p": round(p, 6)}
            return GIVE_UP
        return Call(rungs[len(history)], verify=True)

    def feedback(self, obs) -> None:
        pass


def _plan_decide(pol: Policy, available, history):
    """`baselines.common.PlanRouter.decide` for one policy."""
    rungs = [x for x in pol.rungs if x in available]
    if not rungs:
        return Accept() if history else GIVE_UP
    if not pol.verify:
        return Accept() if history else Call(rungs[0], verify=False)
    if history:
        last = history[-1]
        stop = last.verdict == PASS or (last.verdict == UNKNOWN and pol.on_unknown == ACCEPT)
        if stop or len(history) == len(rungs):
            return Accept()
    return rungs[len(history)]


__all__ = ["RouterV4", "LADDER", "walk_outcome", "table_inputs", "build_ladders", "walk_all",
           "ESCALATE", "ACCEPT"]
