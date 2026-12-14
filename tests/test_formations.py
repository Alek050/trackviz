"""formations.py: EFPI read through kloppy on a cut of 1996435 (the first half's start, which
kloppy reads the direction of play off, and the 2-0's move), its cache the same serially and in
parallel, a frame's formation and roles those of unravelsports' own run, and the layer's lines,
keys and table."""
import json
import re

import matplotlib
import pandas as pd
import pytest

from conftest import requires_data

matplotlib.use("Agg")
pytest.importorskip("unravel")
pytest.importorskip("kloppy")

MID, FRAME = 1996435, 28162
FIRST, SPAN = 1500, (28100, 28300)
STEM = re.compile(rb'"frame":\s*(\d+)')


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """A data root holding a cut of 1996435: its first FIRST frames with a period and SPAN, the
    sheet, the events and the phases as they are."""
    from trackviz.config import data_dir
    from trackviz.io import skillcorner as sc
    real = data_dir()
    out = tmp_path_factory.mktemp("cut")
    folder = out / "matches" / str(MID)
    folder.mkdir(parents=True)
    for suffix in ("match.json", "dynamic_events.csv", "phases_of_play.csv"):
        (folder / f"{MID}_{suffix}").write_bytes(sc.match_file(MID, suffix, real).read_bytes())
    kept, head = [], 0
    with open(sc.match_file(MID, "tracking_extrapolated.jsonl", real), "rb") as f:
        for line in f:
            frame = int(STEM.search(line).group(1))
            if head < FIRST and json.loads(line).get("period") is not None:
                kept.append(line)
                head += 1
            elif SPAN[0] <= frame <= SPAN[1]:
                kept.append(line)
    (folder / f"{MID}_tracking_extrapolated.jsonl").write_bytes(b"".join(kept))
    return out


@requires_data
def test_the_parallel_cache_writes_the_same_bytes_as_the_serial_one(root, tmp_path):
    """One build in this process and one in a worker of build_all give the same file."""
    import shutil

    from trackviz import formations
    other = tmp_path / "other"
    shutil.copytree(root / "matches", other / "matches")
    formations.build(MID, root=root)
    formations.build_all([MID], jobs=2, root=other)
    assert formations.path(MID, root=root).read_bytes() == formations.path(
        MID, root=other).read_bytes()


@requires_data
def test_a_frame_s_formation_and_roles_are_unravelsports_own(root):
    """At FRAME, each team's formation and each player's role in the cache are those of
    unravelsports' EFPI run on kloppy's reading of the same cut, frame by frame and in its 5 s
    windows, the window's taken from EFPI's own segment of that frame; every player on the
    pitch has one."""
    import polars as pl
    from kloppy import skillcorner
    from unravel.soccer import KloppyPolarsDataset
    from unravel.soccer.models.formations.efpi import EFPI

    from trackviz import formations
    from trackviz.io import skillcorner as sc
    data = KloppyPolarsDataset(kloppy_dataset=skillcorner.load(
        meta_data=str(sc.match_file(MID, "match.json", root)),
        raw_data=str(sc.match_file(MID, "tracking_extrapolated.jsonl", root))))
    by_frame = EFPI(dataset=data).fit(every="frame").output.filter(
        (pl.col("frame_id") == FRAME) & (pl.col("id") != "ball")).to_pandas()
    ours = formations.fit(MID, every="frame", root=root)
    ours = ours[ours.frame_id == FRAME].set_index("player_id")
    theirs = by_frame.assign(player_id=by_frame["id"].astype(int)).set_index("player_id")
    assert len(ours) == 22 and set(ours.index) == set(theirs.index)
    assert (ours.position == theirs.position.reindex(ours.index)).all()
    assert (ours.formation == theirs.formation.reindex(ours.index)).all()
    win = EFPI(dataset=data).fit(every="5s").output.to_pandas()
    row = data.data.filter(pl.col("frame_id") == FRAME).row(0, named=True)
    window = pd.Timedelta(seconds=5 * (row["timestamp"].total_seconds() // 5))
    seg = win[(win["period_id"] == row["period_id"]) & (win["id"] != "ball")
              & (win["ball_owning_team_id"] == row["ball_owning_team_id"])
              & (win["5s_id"] == window)]
    seg = seg.assign(player_id=seg["id"].astype(int)).set_index("player_id")
    cached = formations.load(MID, root=root)
    at = cached[cached.frame_id == FRAME].set_index("player_id")
    assert len(at) == 22 and (at.position == seg.position.reindex(at.index)).all()
    assert (at.formation == seg.formation.reindex(at.index)).all()


@requires_data
def test_the_layer_draws_each_formation_as_its_lines_and_one_team_s_roles(root):
    """At FRAME: lines of two players or more in each team's shirt, keyed by the team and its
    formation with the ball or without it as the phases say; the table lists the outfield roles
    of the team without the ball, back to front by its template's lines, and `team` picks the
    other; the frame's own players only."""
    from trackviz import formations, layers
    from trackviz.scene import Scene
    from trackviz.viz.canvas import figure
    scene = Scene.load(MID, root=root)
    ctx = scene.at(FRAME)
    shape, roles = layers.run(layers.get("formations"), ctx)
    on = scene.in_possession(FRAME)
    sides = {m.team for m in shape.marks}
    assert sides == {"home", "away"} and all(len(m.xy) >= 2 for m in shape.marks)
    for m in shape.marks:
        holder = scene.match.team_ids[m.team] == on
        assert m.text.endswith(" with the ball" if holder else " without it")
    without = next(s for s, t in scene.match.team_ids.items() if t != on)
    team_of = scene.match.roster.set_index("player_id").team
    assert set(team_of[roles.values.index]) == {without} and len(roles.values) == 10
    fit = formations.load(MID, root=root)
    mine = fit[(fit.frame_id == FRAME) & (fit.team_id == scene.match.team_ids[without])]
    depth = {r: k for k, row in enumerate(formations.lines(
        mine.formation.iloc[0], scene.match.pitch_length, scene.match.pitch_width)) for r in row}
    ranked = roles.values.sort_values(ascending=False)
    assert [depth[str(r)] for r in ranked] == sorted(depth[str(r)] for r in ranked)
    other = layers.run(layers.get("formations", team="with"), ctx)[1]
    assert set(team_of[other.values.index]) != {without}
    c = figure(scene, FRAME, [layers.get("formations")], legend="side")
    texts = {x.get_text() for x in c.legend.ax.texts}
    assert {m.text for m in shape.marks} <= texts and "Role" in texts
    with pytest.raises(ValueError, match="team"):
        layers.get("formations", team="left")


def test_a_template_s_lines_and_name():
    from trackviz import formations
    assert formations.lines("4231") == [["RB", "RCB", "LCB", "LB"], ["RDM", "LDM"],
                                         ["RW", "CAM", "LW"], ["ST"]]
    assert formations.named("4231") == "4-2-3-1"
    assert formations.named("343flat") == "3-4-3 flat"
