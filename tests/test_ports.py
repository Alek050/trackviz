"""viewer/moved.py and viewer/ports: every layer that is worked out again on a frame with players
moved has a port the page runs, or is one of the page's own; a window carries the inputs the ports
read to the bit, float32 included; the page inlines the ports in a scope of their own; and on the
data each port gives its layer's outputs on moved frames of both pose matches
(docs/prototypes/viewer3d/check_ports.py, which a longer run reads at more frames)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_data
from trackviz import layers
from trackviz.viewer import layers as on_turf
from trackviz.viewer import pack, ports

CHECKS = Path(__file__).parent.parent / "docs" / "prototypes" / "viewer3d"
# the layers the page works out again its own way, off the bodies as drawn (page.html, READ_AGAIN)
PAGE_OWN = {"offside", "vision", "dominant_regions"}


def test_every_layer_that_recomputes_has_a_port_or_is_one_of_the_page_s_own():
    """A layer the page draws, by output type or its own way, and that is offered on a moved frame
    (`Layer.recomputes`) is worked out again there: by a port, or by the page itself, the offside
    line, the nearest player's cells and the vision; one with neither would be offered and not
    drawn."""
    drawn = set(on_turf.default()) | set(on_turf.NATIVE)
    recomputing = {n for n in drawn if layers.available()[n].recomputes}
    assert recomputing - PAGE_OWN <= set(ports.PORTED), sorted(recomputing - PAGE_OWN
                                                             - set(ports.PORTED))
    assert not set(ports.PORTED) - recomputing, "a port of a layer the page does not offer moved"


def test_a_float32_array_travels_to_the_bit_and_one_added_to_a_window_keeps_the_rest():
    """The velocities and the ball go as float32 bytes, since the change between two floats does
    not come back to the bit (`pack`); an array added to a window already built leaves every other
    array, the rotations and the header's other keys as they were."""
    rng = np.random.default_rng(0)
    v = rng.normal(size=(30, 22, 2)).astype(np.float32)
    v[3, 4, 1] = np.nan
    xy = rng.integers(-5000, 5000, size=(30, 22, 2)).astype(np.int16)
    rot = rng.integers(0, 255, size=(10, 22, 4, 5)).astype(np.uint8)
    blob = pack.encode({"n": 1}, {"xy": xy, "in_v": v}, rot, {"a": 1})
    meta, arrays, turned, extra = pack.decode(blob)
    assert arrays["in_v"].tobytes() == v.tobytes()
    more = pack.swap(blob, {"in_ball": v[:, 0]}, {"inputs": [1]})
    meta2, arrays2, turned2, extra2 = pack.decode(more)
    assert np.array_equal(arrays2["xy"], xy) and arrays2["in_v"].tobytes() == v.tobytes()
    assert arrays2["in_ball"].tobytes() == v[:, 0].tobytes() and np.array_equal(turned, turned2)
    assert extra2 == {"a": 1, "inputs": [1]} and meta2 == meta


def test_the_page_inlines_the_ports_in_a_scope_of_their_own():
    """The page holds one place for the ports' scripts, inside a function that hands back PORTS
    alone, so a helper a port names never meets one of the page's: a clash would stop the page."""
    page = (Path(on_turf.__file__).parent / "page.html").read_text()
    assert page.count("/* __PORTS__ */") == 1
    scope = page[page.index("const PORTS = (() => {"):page.index("return PORTS;")]
    assert "/* __PORTS__ */" in scope


@requires_data
@pytest.mark.skipif(shutil.which("node") is None, reason="the ports run in node")
def test_each_port_gives_its_layer_s_outputs_on_moved_frames():
    """On two tracked frames of each pose match, players moved in every way of check_ports.py,
    each port in node gives what its layer gives in Python on the same frame, within the port's
    tolerance (`ports.tolerance`)."""
    for extra in ("databallpy", "accessible_space", "unravel"):
        pytest.importorskip(extra)
    run = subprocess.run([sys.executable, str(CHECKS / "check_ports.py"), "--frames", "2",
                          "--seed", "3"], capture_output=True, text=True, cwd=CHECKS)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    assert "PASS" in run.stdout.splitlines()[-1]


@requires_data
def test_a_window_carries_its_inputs_as_the_ports_read_them():
    """The inputs of a window's tracked frames (`moved.window`): the velocities and the ball as
    float32 equal to the cache's, the cache's row order a permutation of the slots, and the rest
    an entry per frame that strict JSON takes, a NaN in it written "NaN"."""
    from trackviz.scene import Scene
    from trackviz.viewer import moved
    scene = Scene.load(1996435)
    frames = range(28158, 28170)
    contexts = [scene.at(f) for f in frames]
    order = sorted(contexts[0].players["player_id"])
    arrays, per_frame = moved.window(contexts, order)
    p = contexts[5].players.set_index("player_id").loc[order]
    assert np.array_equal(arrays["in_vc"][5], p[["vx_causal", "vy_causal"]].to_numpy(np.float32),
                          equal_nan=True)
    assert np.array_equal(arrays["in_ball"][5], contexts[5].frame[["ball_x", "ball_y", "ball_z"]]
                          .to_numpy(np.float32))
    assert all(sorted(r) == list(range(len(order))) for r in arrays["in_rows"])
    assert len(per_frame) == len(frames) and json.dumps(per_frame, allow_nan=False)
