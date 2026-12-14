"""dominant_regions.py: read off the polygons it returns, each point of the pitch lies in the cell
of the player nearest it, and the cells tile the pitch, on a frame built by hand and on a real
one."""
import numpy as np
import pandas as pd
import pytest
from conftest import requires_data
from matplotlib.path import Path

from trackviz import layers
from trackviz.dominant_regions import DominantRegions
from trackviz.io import Match

MATCH = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
              pd.DataFrame(), {})


def _ctx(players: pd.DataFrame, moved=frozenset()) -> layers.Context:
    return layers.Context(MATCH, pd.Series({"frame_id": 0}), players, moved=moved)


def _area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _owners(out: layers.Marks, points: np.ndarray) -> np.ndarray:
    """The team of the cell each point falls in, read off the polygons."""
    owner = np.full(len(points), "", dtype=object)
    for m in out.marks:
        owner[Path(m.xy[:, :2]).contains_points(points)] = m.team
    return owner


def test_each_point_lies_in_the_cell_of_the_player_nearest_it():
    rng = np.random.default_rng(0)
    p = pd.DataFrame({"player_id": range(6), "team": ["home"] * 3 + ["away"] * 3,
                      "x": rng.uniform(-50, 50, 6), "y": rng.uniform(-30, 30, 6)})
    (out,) = layers.run(DominantRegions(), _ctx(p))
    assert out.style == "kit" and len(out.marks) == 6
    points = np.c_[rng.uniform(-52, 52, 2000), rng.uniform(-33.5, 33.5, 2000)]
    nearest = np.hypot(points[:, None, 0] - p.x.to_numpy(), points[:, None, 1] - p.y.to_numpy())
    want = p.team.to_numpy()[nearest.argmin(1)]
    assert (_owners(out, points) == want).all()
    assert sum(_area(m.xy) for m in out.marks) == pytest.approx(105.0 * 68.0, rel=1e-9)


def test_it_is_found_by_name_has_its_title_and_recomputes_on_a_moved_frame():
    p = pd.DataFrame({"player_id": [1, 2], "team": ["home", "away"], "x": [-10.0, 10.0],
                      "y": [0.0, 0.0]})
    assert isinstance(layers.get("dominant_regions"), DominantRegions)
    (out,) = layers.run(layers.get("dominant_regions"), _ctx(p, moved=frozenset({1})))
    assert out.provenance == "moved"
    home = next(m for m in out.marks if m.team == "home")
    assert home.xy[:, 0].max() == pytest.approx(0.0)
    assert DominantRegions().title(_ctx(p)) == "Space closest to each player"


@requires_data
def test_a_real_frame_gives_22_cells_that_tile_its_pitch():
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    (out,) = layers.run(layers.get("dominant_regions"), scene.at(28183))
    m = scene.match
    assert len(out.marks) == 22 and {k.team for k in out.marks} == {"home", "away"}
    total = sum(_area(k.xy) for k in out.marks)
    assert total == pytest.approx(m.pitch_length * m.pitch_width, rel=1e-9)
