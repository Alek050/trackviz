"""refits.py: what a script refits on the matches present, read back by the layers. With no refit,
or no data at all, the marking and the pressing layers take their shipped fit and floors; a refit
written is read back as written and stamped with the files of the matches present, the floors one
row a layer, and the layers draw with it unless given values of their own; a fit is kept to the
digits its measure prints, the goal's weight taking what the other two leave."""
import numpy as np
import pytest

from trackviz import cache, layers, marking, pressing, refits


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A data root of its own, with no match in it, as the package's default."""
    (tmp_path / "matches").mkdir()
    monkeypatch.setenv("TRACKVIZ_DATA", str(tmp_path))
    return tmp_path


def test_with_no_refit_or_no_data_the_layers_take_their_shipped_values(root, monkeypatch):
    for where in (root, root / "no data here"):
        monkeypatch.setenv("TRACKVIZ_DATA", str(where))
        assert marking.fitted() == (marking.GAMMA, marking.SIGMA_M, marking.RHO_10FPS)
        lay = layers.get("marking")
        assert lay.floor == marking.FLOOR and lay.gamma == marking.GAMMA
        assert lay.sigma == marking.SIGMA_M
        assert lay.stay_per_s == pytest.approx(marking.RHO_10FPS ** 10, rel=1e-15)
        assert layers.get("pressing_intensity").floor == pressing.FLOOR


def test_a_refit_is_read_back_and_drawn_with_unless_the_layer_is_given_its_own(root):
    refits.write(refits.MARKING, marking.published((0.7, 0.2, 0.1), 3.5, 0.98))
    refits.set_floor("marking", 0.2)
    refits.set_floor("pressing_intensity", 0.1)
    refits.set_floor("marking", 0.3)
    assert marking.fitted() == ((0.7, 0.2, 0.1), 3.5, 0.98)
    floors = refits.read(refits.FLOORS)
    assert dict(zip(floors["layer"], floors["floor"])) == {"marking": 0.3,
                                                          "pressing_intensity": 0.1}
    assert cache.fresh(refits.path(refits.MARKING), refits.sources())
    lay = layers.get("marking")
    assert (lay.floor, lay.gamma, lay.sigma) == (0.3, (0.7, 0.2, 0.1), 3.5)
    assert lay.stay_per_s == pytest.approx(0.98 ** 10, rel=1e-15)
    assert layers.get("pressing_intensity").floor == 0.1
    own = layers.get("marking", floor=0.5, gamma=(0.6, 0.2, 0.2), sigma=2.0, stay_per_s=0.9)
    assert (own.floor, own.gamma, own.sigma, own.stay_per_s) == (0.5, (0.6, 0.2, 0.2), 2.0, 0.9)
    assert layers.get("pressing_intensity", floor=0.4).floor == 0.4


def test_a_fit_is_kept_to_the_digits_its_measure_prints():
    """Rounded alone, 0.12346, 0.23456 and 0.64198 would give 0.1235, 0.2346 and 0.6420, which sum
    to 1.0001; the goal's weight takes the rest, 0.6419."""
    row = marking.published((0.791149, 0.111149, 0.097702), 4.10149, 0.993334).iloc[0]
    assert row.to_dict() == {"gamma_o": 0.7911, "gamma_b": 0.1111, "gamma_g": 0.0978,
                             "sigma_m": 4.101, "rho_10fps": 0.99333}
    rest = marking.published((0.12346, 0.23456, 0.64198), 1.0, 0.5).iloc[0]
    assert (rest["gamma_o"], rest["gamma_b"], rest["gamma_g"]) == (0.1235, 0.2346, 0.6419)
    assert np.isclose(rest["gamma_o"] + rest["gamma_b"] + rest["gamma_g"], 1.0, rtol=0,
                      atol=1e-12)
