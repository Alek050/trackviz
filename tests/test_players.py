"""viz/players.py: the tokens in their kits, the keepers in theirs, the carrier from the events,
and the ball with its shadow and its height."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from conftest import requires_data  # noqa: E402
from trackviz import kitcolours, layers, style  # noqa: E402
from trackviz.io import Match  # noqa: E402
from trackviz.viz import Theme, canvas, players  # noqa: E402

ROSTER = pd.DataFrame({"player_id": [1, 2, 3, 4], "team": ["home", "home", "away", "away"],
                       "jersey_number": [1, 9, 1, 4], "position": ["GK", "CF", "GK", "SUB"],
                       "short_name": ["A. Keeper", "B. Nine", "C. Keeper", "D. Four"]})
SHEET = {"home_team_kit": {"jersey_color": "#60afff", "number_color": "#0000a0"},
         "away_team_kit": {"jersey_color": "#ffff00", "number_color": "#ff0000"}}


def _ctx(ball=(0.0, 0.0, 0.1), events=None):
    match = Match(1, 105.0, 68.0, ("left_to_right", "right_to_left"), {"home": 10, "away": 20},
                  ROSTER, SHEET)
    frame = pd.Series({"frame_id": 5, "ball_x": ball[0], "ball_y": ball[1], "ball_z": ball[2]})
    pl = pd.DataFrame({"frame_id": 5, "player_id": [1, 2, 3, 4], "team": ROSTER["team"],
                       "x": [-50.0, 10.0, 50.0, -5.0], "y": [0.0, 5.0, 0.0, -5.0]})
    return layers.Context(match, frame, pl, events if events is not None else pd.DataFrame())


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    made = []
    yield made
    for c in made:
        plt.close(c.fig)


def test_keepers_wear_the_keeper_kits_and_a_sub_the_teams():
    """A keeper is the sheet's GK; a substitute's role is SUB, so it reads as outfield."""
    kits = kitcolours.match_kits(SHEET, style.avoid(style.palette()))
    got = players.player_colours(_ctx(), kits).set_index("player_id")
    assert got.loc[1, "shirt"] == kits["home keeper"].shirt
    assert got.loc[3, "shirt"] == kits["away keeper"].shirt
    assert got.loc[2, "shirt"] == "#60afff" and got.loc[4, "shirt"] == "#ffff00"
    assert got.loc[2, "number"] == "#0000a0"


def test_the_carrier_is_the_events_player_possession_under_way():
    ev = pd.DataFrame({"event_type": ["player_possession", "off_ball_run", "player_possession"],
                       "player_id": [2, 4, 3], "frame_start": [1, 2, 4]})
    assert players.on_the_ball(_ctx(events=ev)) == 3
    assert players.on_the_ball(_ctx(events=ev.iloc[:2])) == 2
    assert players.on_the_ball(_ctx(events=ev.iloc[1:2])) is None
    assert players.on_the_ball(_ctx()) is None


def test_tokens_are_drawn_in_metres_with_their_numbers(figure):
    c = canvas.canvas(105, 68, "x", legend=False)
    figure.append(c)
    kits = kitcolours.match_kits(SHEET, style.avoid(c.theme.palette))
    ev = pd.DataFrame({"event_type": ["player_possession"], "player_id": [2], "frame_start": [5]})
    ctx = _ctx(events=ev)
    arts = players.draw_players(c.ax, ctx, players.player_colours(ctx, kits), c.theme)
    discs = [a for a in arts if hasattr(a, "get_radius")]
    assert sorted(round(d.get_radius(), 3) for d in discs) == sorted(
        [players.TOKEN_M / 2] * 4 + [players.TOKEN_M / 2 + players.RING_M])
    numbers = [a for a in arts if not hasattr(a, "get_radius")]
    assert len(numbers) == 4


def test_a_number_s_ink_sits_on_the_token_s_centre(figure):
    """Measured on the drawn path in data units: the middle of each number's ink is the token's
    centre, for one digit and for two, whatever the font's own box would do."""
    c = canvas.canvas(105, 68, "x", legend=False)
    figure.append(c)
    kits = kitcolours.match_kits(SHEET, style.avoid(c.theme.palette))
    ctx = _ctx()
    arts = players.draw_players(c.ax, ctx, players.player_colours(ctx, kits), c.theme)
    numbers = [a for a in arts if not hasattr(a, "get_radius")]
    for patch, row in zip(numbers, ctx.players.itertuples()):
        ink = patch.get_path().transformed(patch.get_transform() - c.ax.transData).get_extents()
        assert (ink.x0 + ink.x1) / 2 == pytest.approx(row.x, abs=1e-6)
        assert (ink.y0 + ink.y1) / 2 == pytest.approx(row.y, abs=1e-6)
        assert ink.height < players.TOKEN_M * players.NUMBER_SHARE


def test_a_number_goes_with_its_token_so_a_token_on_top_hides_the_one_under(figure):
    """Two players on one spot: the second token covers the first and its number, and every
    token and number stays under the names (7) and the tags (7.5)."""
    c = canvas.canvas(105, 68, "x", legend=False)
    figure.append(c)
    ctx = _ctx()
    ctx.players.loc[ctx.players["player_id"] == 4, ["x", "y"]] = (10.0, 5.0)    # on player 2
    kits = kitcolours.match_kits(SHEET, style.avoid(c.theme.palette))
    arts = players.draw_players(c.ax, ctx, players.player_colours(ctx, kits), c.theme)
    discs = [a.get_zorder() for a in arts if hasattr(a, "get_radius")]
    numbers = [a.get_zorder() for a in arts if not hasattr(a, "get_radius")]
    assert all(d < n < nxt for d, n, nxt in zip(discs, numbers, discs[1:]))
    assert max(numbers) < 7


def test_a_moved_player_s_token_is_edged_in_dashes_over_the_stage(figure):
    """Player 2 moved: on his token's edge, the stage's colour and over it the theme's dashes in
    the ink, as heavy as the carrier's ring, both between his token and his number, so a token
    drawn over his hides them too. Nobody else's edge is dashed, and a real frame draws none."""
    from dataclasses import replace
    c = canvas.canvas(105, 68, "x", legend=False)
    figure.append(c)
    kits = kitcolours.match_kits(SHEET, style.avoid(c.theme.palette))
    ctx = replace(_ctx(), moved=frozenset({2}))
    colours = players.player_colours(ctx, kits)
    arts = players.draw_players(c.ax, ctx, colours, c.theme)
    discs = [a for a in arts if hasattr(a, "get_radius") and a.get_fill()]
    numbers = [a for a in arts if not hasattr(a, "get_radius")]
    under, dashes = [a for a in arts if hasattr(a, "get_radius") and not a.get_fill()]
    p = c.theme.palette
    for ring, colour in ((under, p.stage), (dashes, p.ink)):
        assert ring.center == (10.0, 5.0) and ring.get_radius() == players.TOKEN_M / 2
        assert np.allclose(ring.get_edgecolor()[:3], style.srgb([colour])[0], atol=1e-3)
    assert under.get_linestyle() == "solid" and dashes.get_linestyle() == Theme.linestyle("moved")
    assert dashes.get_linewidth() == players.MOVED_PT == players.RING_PT < under.get_linewidth()
    assert (discs[1].get_zorder() < under.get_zorder() < dashes.get_zorder()
            < numbers[1].get_zorder() < discs[2].get_zorder())
    real = players.draw_players(c.ax, _ctx(), colours, c.theme)
    assert not [a for a in real if hasattr(a, "get_radius") and not a.get_fill()]


def test_the_ball_casts_its_shadow_as_far_as_it_is_high_and_says_so_above_a_high_pass_if_asked(
        figure):
    c = canvas.canvas(105, 68, "x", legend=False)
    figure.append(c)
    low = players.draw_ball(c.ax, _ctx(ball=(10.0, 5.0, 0.11)), c.theme, height=True)
    high = players.draw_ball(c.ax, _ctx(ball=(10.0, 5.0, 3.0)), c.theme, height=True)
    shadow = high[0].center
    assert np.hypot(shadow[0] - 10.0, shadow[1] - 5.0) == pytest.approx(3.0)
    assert any(getattr(a, "get_text", lambda: "")() == "3.0 m" for a in high)
    assert not any(hasattr(a, "get_text") for a in low)
    unasked = players.draw_ball(c.ax, _ctx(ball=(10.0, 5.0, 3.0)), c.theme)
    assert not any(hasattr(a, "get_text") for a in unasked) and len(unasked) == len(high) - 1
    assert players.draw_ball(c.ax, _ctx(ball=(np.nan, np.nan, np.nan)), c.theme) == []


def test_words_on_the_pitch_sit_on_a_halo_the_ink_reads_on_at_text_contrast(figure):
    """A name or the ball's height is haloed, and a wide halo is its background (WCAG 2.1, SC
    1.4.3, 4.5:1): the mode's ink on the stage, or on the turf, in either mode, the light grey on
    the dark stripe, where the light mode's near-black held 3.88:1 at most."""
    for mode in ("dark", "light"):
        c = canvas.canvas(105, 68, "x", legend=False, turf=True,
                          theme=Theme(palette=style.palette("trackviz", mode)))
        figure.append(c)
        p = c.theme.palette
        assert players.word(p, "stage") == (p.ink, p.stage)
        assert players.word(p, "turf") == (style.INKS[0], p.turf_dark)
        assert max(style.contrast(style.INKS[1], s) for s in (p.turf, p.turf_dark)) < 4.5
        assert all(style.contrast(*players.word(p, s)) >= 4.5 for s in ("stage", "turf"))
        high = players.draw_ball(c.ax, _ctx(ball=(10.0, 5.0, 3.0)), c.theme, surface="turf",
                                 height=True)
        (height,) = [a for a in high if hasattr(a, "get_text")]
        assert height.get_path_effects()[0]._gc["foreground"] == p.turf_dark
        assert height.get_color() == style.INKS[0]


def test_words_on_the_pitch_are_cut_where_the_figure_s_window_ends(figure):
    """Every mark on the pitch's axes is clipped to them, a name and the ball's height too, so a
    window cuts them at its edge: read off the pixels at 100 dpi, the height of a ball on the
    window's right edge leaves no ink right of the axes."""
    c = canvas.canvas(105, 68, "x", legend=False, window=(-20.0, 20.0, -15.0, 15.0),
                      theme=Theme(dpi=100))
    figure.append(c)
    ctx = _ctx(ball=(19.8, 5.0, 3.0))
    kits = kitcolours.match_kits(SHEET, style.avoid(c.theme.palette))
    arts = players.draw_players(c.ax, ctx, players.player_colours(ctx, kits), c.theme, names=True)
    words = [a for a in arts + players.draw_ball(c.ax, ctx, c.theme, height=True)
             if hasattr(a, "get_text")]
    assert len(words) == 5 and all(w.get_clip_on() for w in words)
    c.fig.set_dpi(100)
    with c.theme:
        c.fig.canvas.draw()
    img = np.asarray(c.fig.canvas.buffer_rgba())[..., :3].astype(int)
    box, h = c.ax.get_window_extent(), img.shape[0]
    right = img[int(h - box.y1):int(h - box.y0), int(box.x1) + 2:]
    assert not (np.abs(right - style.srgb([c.theme.palette.stage])[0] * 255).max(-1) > 24).any()


@requires_data
def test_a_real_frame_dresses_its_22_and_its_carrier_is_the_events(figure):
    """Klimala's goal: Hollman on the ball at 28160; at 28183 the pass is in flight and nobody has
    it, where the tracking names an Adelaide player; Lolley's one-touch cross at 28188."""
    from trackviz.scene import Scene
    scene = Scene.load(1996435)
    ctx = scene.at(28183)
    kits = kitcolours.match_kits(scene.match.sheet, style.avoid(style.palette()))
    colours = players.player_colours(ctx, kits)
    assert len(colours) == 22 and (colours["shirt"] == kits["home keeper"].shirt).sum() == 1
    assert (colours["shirt"] == kits["away keeper"].shirt).sum() == 1
    assert players.on_the_ball(ctx) is None
    assert scene.frames.loc[28183, "ball_poss_team_id"] == scene.match.team_ids["away"]
    assert players.on_the_ball(scene.at(28160)) == 133852
    assert players.on_the_ball(scene.at(28188)) == 18573
