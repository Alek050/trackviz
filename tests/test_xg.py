"""xg.py: the location's value against the library it takes its form from, and on the data. The
features are accessible-space's own, measured on its 52.5 m goal and moved to each pitch's line;
the fit recovers known coefficients and the base rate; the shots split as the DAS xG measure's
sheet reads them (docs/research/checks/das_xg.prereg.md), this release's counts pinned on purpose;
and the fit is cached and read back unchanged."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from conftest import requires_data
from trackviz import xg
from trackviz.io import skillcorner as sc


def test_the_features_are_the_librarys_with_the_goal_on_each_pitchs_line():
    utility = pytest.importorskip("accessible_space.utility")
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-5, 53, 2000), rng.uniform(-34, 34, 2000)
    for goal in (52.0, 52.5, 53.0):
        ours = xg.features(x, y, goal)
        assert ours[:, 0] == pytest.approx(utility._dist_to_opp_goal(x, y, goal), abs=1e-12)
        # the library's angle has its goal at 52.5 m: a pitch's own line is the spot moved along
        assert ours[:, 1] == pytest.approx(utility._opening_angle_to_goal(x - (goal - 52.5), y),
                                           abs=1e-12)


def test_the_logistic_fit_recovers_known_coefficients_and_the_base_rate():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50_000, 2))
    b = np.array([-2.0, 0.8, -0.5])
    y = (rng.random(len(X)) < expit(b[0] + X @ b[1:])).astype(float)
    assert xg.logistic(X, y) == pytest.approx(b, abs=0.03)
    rate = (rng.random(400) < 0.12).astype(float)
    assert xg.logistic(np.empty((400, 0)), rate)[0] == pytest.approx(logit(rate.mean()), abs=1e-9)
    shrunk, free = xg.logistic(X[:300], y[:300], l2=1.0), xg.logistic(X[:300], y[:300])
    assert np.all(np.abs(shrunk[1:]) < np.abs(free[1:]))


def test_the_value_is_the_logistic_of_the_features_in_any_shape():
    coef = np.array([-1.0, -0.1, 1.5])
    x, y = np.array([[40.0, 50.0], [30.0, 10.0]]), np.array([[0.0, 2.0], [-10.0, 20.0]])
    v = xg.value(x, y, 52.5, coef)
    expected = expit(coef[0] + xg.features(x.ravel(), y.ravel(), 52.5) @ coef[1:])
    assert v.shape == (2, 2) and v.ravel() == pytest.approx(expected)


@requires_data
def test_the_shots_split_as_the_measure_reads_them():
    s = pd.concat([xg.shots(m) for m in sc.match_ids()], ignore_index=True)
    counts = s["left_out"].value_counts().to_dict()
    assert len(s) == 526 and int(s["goal"].sum()) == 61
    assert counts == {"": 417, "from a set piece": 54, "a header": 43,
                      "assisted from a set piece": 12}
    assert int(s.loc[s["left_out"] == "", "goal"].sum()) == 49
    assert (s["x"] <= s["goal_x"]).all()


@requires_data
def test_the_fit_reads_distance_against_and_angle_for_and_is_cached():
    first, again = xg.fit(), xg.fit()
    assert (first == again).all()
    assert first[1] < 0 < first[2]
