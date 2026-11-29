"""S5.5 checkpoint 1 read-outs (docs/research/S5_5_spec.md §6.1, §6.4): the recorded ladder walk
equals `policy.cheap_first_ladder`, the flip reverses one test, and the intervals are the stated
Beta quantiles. Toy numbers only."""

import math

import pandas as pd
import pytest
from scipy.stats import beta

from router.core.policy import cheap_first_ladder
from router.experiments.s5_5_cp1 import _beats, _c_shape, jeffreys_interval, shrunk_interval, walk_tests

CANDS = [("a", 1.0, 0.5), ("b", 2.0, 0.1), ("c", 4.0, 0.9), ("d", 12.0, 0.99)]


def test_walk_equals_cheap_first_ladder():
    for target in [("t", 10.0), ("t", 3.0), ("t", 0.5)]:
        ladder, tests = walk_tests(target, CANDS)
        assert ladder == cheap_first_ladder(target, CANDS)
        assert all(t["cost"] < t["c_first"] for t in tests)


def test_walk_records_each_test_in_order():
    ladder, tests = walk_tests(("t", 10.0), CANDS)
    # c (4.0): q 0.9 > 0.4 passes; b (2.0): 0.1 > 0.5 fails; a (1.0): 0.5 > 0.25 passes
    assert [t["model"] for t in tests] == ["c", "b", "a"]
    assert [t["passes"] for t in tests] == [True, False, True]
    assert ladder == ("a", "c", "t")
    assert tests[1]["c_first"] == 4.0 and math.isclose(tests[1]["ratio"], 0.5)


def test_flip_reverses_one_test():
    alt, _ = walk_tests(("t", 10.0), CANDS, flip=1)       # b goes in front of c
    assert alt == ("b", "c", "t")                            # a: 0.5 > 1/2 fails, not added
    alt0, _ = walk_tests(("t", 10.0), CANDS, flip=0)       # c left out
    assert alt0[-1] == "t" and "c" not in alt0


def test_intervals():
    lo, hi = jeffreys_interval(3, 10)
    assert math.isclose(lo, beta.ppf(0.05, 3.5, 7.5)) and math.isclose(hi, beta.ppf(0.95, 3.5, 7.5))
    assert shrunk_interval(3, 10, math.inf, 0.4) is None
    lo, hi = shrunk_interval(3, 10, 5.0, 0.4)
    assert math.isclose(lo, beta.ppf(0.05, 5.0, 10.0))


def test_shapes():
    g = pd.Series([0.0, 0.0, 0.5, -1.0, -2.0, -2.1])
    s = pd.Series([0.0, 1.0, 0.0, 5.0, 0.1, 5.0])
    assert _beats(g, s).tolist() == [False, True, True, False, False, False]
    assert _c_shape(g, s).tolist() == [False, True, False, True, True, False]


@pytest.mark.parametrize("q", [0.0, 0.25])
def test_equality_is_not_cheaper(q):
    # q == c / c_first does not pay (policy.cheap_first_pays)
    ladder, tests = walk_tests(("t", 4.0), [("x", 1.0, q)])
    assert tests[0]["passes"] is False and ladder == ("t",)
