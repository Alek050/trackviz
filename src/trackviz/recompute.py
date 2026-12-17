"""SkillCorner's geometric event attributes, recomputed from the tracking with the definitions its
Dynamic Events specification writes down (2025-02-16; each function cites its page).

This is what lets a frame where a player has been moved keep these attributes: on the real frames
the recomputation agrees with the provider's values on most events
(docs/data_specs/sample_sizes.md, "Provider attributes recomputed from the tracking"). Every
function reads a `Scene`, one frame seen by one team in the frame where that team attacks +x, which
is the frame the provider's values are in. Each attribute is named as the provider's column,
without its `_start` or `_end`.

The lines of the block and the passes that break them are rebuilt the same way, from the provider's
written rule and the filters it names; the rest of the model it filters with is not written down,
so they agree on most completed passes rather than all of them
(docs/research/checks/line_breaks.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from .events import sign

AHEAD_M = 3.0          # p. 25: ahead or behind the carrier by at least 3 m, else on the same line
PRESSERS_RADIUS_M = 5.0
FORWARD_DEG = 45.0     # p. 24: forward is within 45 degrees of the attack
THROUGH_GAP_M = 30.0   # p. 17: the provider drops a pass through two defenders 30 m apart
LINES = ("last", "second_last", "first")


@dataclass(frozen=True, eq=False)
class Scene:
    """One frame seen by one team, attacking +x.

    ids       player ids, (n,)
    xy        positions in metres, (n, 2), in that team's attacking frame
    opponent  (n,) True for the other team's players
    keeper    (n,) True for goalkeepers
    """

    ids: np.ndarray
    xy: np.ndarray
    opponent: np.ndarray
    keeper: np.ndarray

    @classmethod
    def of(cls, players: pd.DataFrame, team: str, attacking_side: str,
           keepers: set[int] | frozenset[int]) -> Scene:
        """The players-table rows of one frame as `team` ('home' or 'away') sees them, attacking
        in `attacking_side`, the provider's name for that team's direction in the period.
        `keepers` holds the goalkeepers' ids, with no default because n_opponents_ahead,
        defensive_lines and last_defensive_line_x leave the keeper out."""
        s = sign(pd.Series([attacking_side]))[0]
        ids = players["player_id"].to_numpy()
        return cls(ids=ids, xy=s * players[["x", "y"]].to_numpy(float),
                   opponent=(players["team"] != team).to_numpy(),
                   keeper=np.isin(ids, list(keepers)))

    def at(self, player_id: int) -> np.ndarray:
        """(2,) position of one player; KeyError when the player is not in the frame."""
        found = self.xy[self.ids == player_id]
        if len(found) == 0:
            raise KeyError(f"player {player_id} is not in the frame")
        return found[0]


def separation(scene: Scene, player_id: int) -> float:
    """p. 64: distance to the closest opponent."""
    return float(np.hypot(*(scene.xy[scene.opponent] - scene.at(player_id)).T).min())


def inside_defensive_shape(scene: Scene, player_id: int) -> bool:
    """p. 63: inside the smallest convex polygon that contains all the opponents."""
    return bool(Delaunay(scene.xy[scene.opponent]).find_simplex(scene.at(player_id)) >= 0)


def n_opponents_ahead(scene: Scene, player_id: int) -> int:
    """p. 84: opponents further along the attack, the goalkeeper excluded."""
    ahead = scene.xy[:, 0] > scene.at(player_id)[0]
    return int((ahead & scene.opponent & ~scene.keeper).sum())


def n_teammates_ahead(scene: Scene, player_id: int) -> int:
    """p. 64: teammates further along the attack."""
    return int(((scene.xy[:, 0] > scene.at(player_id)[0]) & ~scene.opponent).sum())


def last_defensive_line_x(scene: Scene) -> float:
    """p. 63: x of the last defender, the deepest outfield opponent along the attack. It is the
    second-last opponent, who sets the offside line, whenever the goalkeeper is the deepest."""
    return float(scene.xy[scene.opponent & ~scene.keeper, 0].max())


def defensive_lines(scene: Scene, structure: int) -> dict[str, np.ndarray]:
    """pp. 12-15: the opponents' lines, rebuilt from the provider's `defensive_structure`.

    The structure is its template's rows from the back, so 4231 is four, two, three and one. The
    scene's outfield opponents fill those rows in order of depth, a row of two or more is a line,
    and each line is its player ids across the pitch, keyed as the provider names them: `last`
    nearest their goal, `second_last`, and `first` the furthest when there are three. Raises when
    the rows do not add up to the outfield opponents in the scene.
    """
    outfield = scene.opponent & ~scene.keeper
    ids, xy = scene.ids[outfield], scene.xy[outfield]
    sizes = [int(c) for c in str(int(structure))]
    if sum(sizes) != len(ids):
        raise ValueError(f"structure {structure} has {sum(sizes)} players, the scene {len(ids)}")
    # Their goal is at +x in the attackers' frame, so the deepest row comes first.
    rows = [r for r in np.split(np.argsort(-xy[:, 0], kind="stable"), np.cumsum(sizes)[:-1])
            if len(r) >= 2]
    named = dict(zip(LINES[:2], rows)) | ({"first": rows[-1]} if len(rows) >= 3 else {})
    # stable, so two players level across the pitch keep the frame's order, as every sort here
    # does: numpy's default sort orders ties by how the processor's SIMD runs it
    return {name: ids[r[np.argsort(xy[r, 1], kind="stable")]] for name, r in named.items()}


def line_crossing(line: np.ndarray, at_pass: Scene, at_reception: Scene, ball_pass: np.ndarray,
                  ball_reception: np.ndarray) -> tuple[str | None, float]:
    """pp. 15-16, the written rule before the provider's filter: 'through' or 'around' when the
    ball is behind `line` at the pass and beyond it at the reception, else None; and, for a through
    break, the metres between the two players of the line the ball passes between (NaN otherwise).

    A line is the segments joining its players across the pitch, held flat past its end players.
    The break is through when the pass crosses the line, as it stands at the pass, between the end
    players, and around otherwise. Ball positions are (2,) in the scenes' frame.
    """
    before, after = _polyline(at_pass, line), _polyline(at_reception, line)
    if _past_line(before, ball_pass) or not _past_line(after, ball_reception):
        return None, np.nan
    y = _crossing_y(before, ball_pass, ball_reception)
    if y is None or not before[0, 1] <= y <= before[-1, 1]:
        return "around", np.nan
    k = min(int(np.searchsorted(before[:, 1], y, side="right")), len(before) - 1)
    return "through", float(np.hypot(*(before[k] - before[k - 1])))


def line_break(line: np.ndarray, at_pass: Scene, at_reception: Scene, ball_pass: np.ndarray,
               ball_reception: np.ndarray, around_within_deg: float = FORWARD_DEG,
               through_gap_m: float = THROUGH_GAP_M, min_pass_m: float = 0.0) -> str | None:
    """pp. 15-17: the written rule (`line_crossing`) with the filters the provider names for the
    breaks its model drops (p. 17): an around break must be forward, within `around_within_deg` of
    the attack; a through break must pass between players at most `through_gap_m` apart; and a pass
    shorter than `min_pass_m` breaks nothing. The provider gives no length for that last one, and
    on these matches every length tried lowers the agreement, so it is off by default
    (docs/research/checks/line_breaks.py).
    """
    kind, gap = line_crossing(line, at_pass, at_reception, ball_pass, ball_reception)
    d = ball_reception - ball_pass
    if kind is None or np.hypot(*d) < min_pass_m:
        return None
    if kind == "through":
        return kind if gap <= through_gap_m else None
    return kind if abs(np.degrees(np.arctan2(d[1], d[0]))) <= around_within_deg else None


def _polyline(scene: Scene, ids: np.ndarray) -> np.ndarray:
    xy = np.stack([scene.at(i) for i in ids])
    return xy[np.argsort(xy[:, 1], kind="stable")]


def _past_line(line: np.ndarray, point: np.ndarray) -> bool:
    return bool(point[0] > np.interp(point[1], line[:, 1], line[:, 0]))


def _crossing_y(line: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    """Where the segment a -> b first passes the line, exactly: between the line's corners the gap
    is linear along the segment."""
    d = b - a
    corners = (line[:, 1] - a[1]) / d[1] if d[1] else np.empty(0)
    t = np.unique(np.r_[0.0, 1.0, corners[(corners > 0) & (corners < 1)]])
    p = a + t[:, None] * d
    gap = p[:, 0] - np.interp(p[:, 1], line[:, 1], line[:, 0])
    k = np.flatnonzero((gap[:-1] <= 0) & (gap[1:] > 0))
    if not len(k):
        return None
    k = k[0]
    return float(p[k, 1] + gap[k] / (gap[k] - gap[k + 1]) * (p[k + 1, 1] - p[k, 1]))


def distance(scene: Scene, player_id: int, other_id: int) -> float:
    """pp. 50 and 61: distance between two players, to the carrier or to the player targeted."""
    return float(np.hypot(*(scene.at(player_id) - scene.at(other_id))))


def location(scene: Scene, player_id: int, carrier_id: int) -> str:
    """p. 25: 'ahead', 'same_line' or 'behind' the carrier, by AHEAD_M along the attack."""
    dx = scene.at(player_id)[0] - scene.at(carrier_id)[0]
    return "ahead" if dx >= AHEAD_M else "behind" if dx <= -AHEAD_M else "same_line"


def goal_side(scene: Scene, player_id: int, target_id: int, pitch_length: float) -> bool:
    """p. 62: closer than the player targeted to the centre of its own goal line."""
    goal = np.array([-pitch_length / 2, 0.0])
    return bool(np.hypot(*(scene.at(player_id) - goal)) < np.hypot(*(scene.at(target_id) - goal)))


def n_player_targeted_opponents_within(scene: Scene, target_id: int,
                                       radius: float = PRESSERS_RADIUS_M) -> int:
    """p. 64: players of the scene's team within `radius` of the player it targets, an opponent."""
    near = np.hypot(*(scene.xy[~scene.opponent] - scene.at(target_id)).T) <= radius
    return int(near.sum())


def event_attributes(event: pd.Series | tuple, scene: Scene,
                     pitch_length: float) -> dict[str, float | bool | str]:
    """The attributes checked against the provider, recomputed for one event on `scene`, its own
    team's view of the event's frame, keyed by the provider's column.

    Only the event types each was checked on (docs/data_specs/sample_sizes.md). An attribute whose
    other player, the target or the carrier, is not in the frame is left out. `event` is a row with
    event_type, player_id, player_targeted_id and player_in_possession_id, as a Series or
    `DataFrame.itertuples` gives it.
    """
    kind, me = event.event_type, event.player_id
    out = {}
    if kind != "on_ball_engagement":
        out["separation_start"] = separation(scene, me)
    if kind == "player_possession":
        out |= {"inside_defensive_shape_start": inside_defensive_shape(scene, me),
                "n_opponents_ahead_start": n_opponents_ahead(scene, me),
                "n_teammates_ahead_start": n_teammates_ahead(scene, me),
                "last_defensive_line_x_start": last_defensive_line_x(scene)}
    elif kind == "on_ball_engagement" and event.player_targeted_id in scene.ids:
        target = event.player_targeted_id
        out |= {"interplayer_distance_start": distance(scene, me, target),
                "goal_side_start": goal_side(scene, me, target, pitch_length),
                "n_player_targeted_opponents_within_5m_start":
                    n_player_targeted_opponents_within(scene, target)}
    elif kind in ("passing_option", "off_ball_run") and event.player_in_possession_id in scene.ids:
        carrier = event.player_in_possession_id
        out |= {"distance_to_player_in_possession_start": distance(scene, me, carrier),
                "location_to_player_in_possession_start": location(scene, me, carrier)}
    return out
