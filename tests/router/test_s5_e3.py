"""E3 helpers (docs/research/S5_spec.md §13.4) on toy data: rho's tie rule, the rates per noise type,
and the no-signal mask."""

import numpy as np
import pandas as pd
import pytest

from router.experiments import s5_e3 as E
from router.sim.verifier import UNKNOWN, NoiseVerifier


def test_rho_average_ranks_ascending_by_failure():
    truth = pd.DataFrame({"a": [True, True, False, False], "b": [True, False, False, True]},
                         index=["t0", "t1", "t2", "t3"])
    # mean failure: t0 0, t1 0.5, t2 1, t3 0.5 -> ranks 1, 2.5, 4, 2.5 over n = 4
    assert E.rho(truth).tolist() == [0.25, 0.625, 1.0, 0.625]
    assert E.rho(truth).mean() == pytest.approx((4 + 1) / (2 * 4))


def test_rates_by_type():
    r = pd.Series([0.25, 0.5, 1.0], index=["x", "y", "z"])
    assert E.rates("none", 0.0, r) == (0.0, 0.0)
    assert E.rates("uniform", 0.2, r) == (0.2, 0.2)
    assert E.rates("one_sided", 0.2, r) == (0.2, 0.0)
    assert E.rates("false_reject_only", 0.2, r) == (0.0, 0.2)
    fp, fr = E.rates("difficulty", 0.3, r)
    assert fp.tolist() == pytest.approx([0.15, 0.3, 0.6]) and fr is fp
    assert E.rates("difficulty", 0.6, r)[0].tolist() == pytest.approx([0.3, 0.6, 1.0])   # clipped
    with pytest.raises(ValueError):
        E.rates("both", 0.1, r)
    assert [c for c in E.configs()][0] == ("none", 0.0) and len(list(E.configs())) == 13


def test_mask_keeps_unjudged_cells_unknown_and_realised_rates():
    idx = pd.Index([f"t{i}" for i in range(400)])
    truth = pd.DataFrame({"a": np.arange(400) % 2 == 0, "b": True}, index=idx)
    ns = pd.DataFrame(False, index=idx, columns=["a", "b"])
    ns.loc[idx[:100], "a"] = True
    nv = NoiseVerifier(truth, false_pass=0.3, false_reject=0.0, seed=0, no_signal=ns, stream=E.STREAM)
    assert all(nv.check(t, "a").verdict == UNKNOWN and not nv.check(t, "a").ran for t in idx[:100])
    rr = E.realised(nv, truth, ~ns)
    assert rr["realised_false_reject"] == 0.0
    assert rr["n_judged_true_failures"] == 150 and rr["n_judged_true_successes"] == 150 + 400
    assert 0.15 < rr["realised_false_pass"] < 0.45
