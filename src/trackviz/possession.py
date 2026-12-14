"""The player possession under way as SkillCorner values it: how pressed the player on the ball is,
how many passing options he has, and what the possession and its pass are worth in the provider's
expected possession value.

The pressure is a ring round the carrier in the pressure's red, outside his own ring, as wide as the
band of the provider's measure taken by the frame: the one at the possession's start until its last
touch, and the one at its end from then, so the ring says only what has been measured, each band
from the moment it is taken. The measure is the overall pressure, the provider's model over the
other four, as its articles on pressure describe it, or any of the four by keyword; two of them are
given at the start only. Level 1, no pressure or very easy, draws no ring, and the legend keys the
other four widths by the band's words. The options and the EPV go off the pitch, in the carrier's
row of the table beside it, and his chances of losing the ball and of a shot where asked for. The
EPV is the change the possession made carrying the ball and the change its pass made, apart, as the
provider splits them, to a tenth of a point, which is what fits the column beside the pitch; any of
the twelve columns is a keyword away. Every value is the provider's model, defined only in its
README, so nothing is offered on a moved frame.

    (ring,) = layers.run(layers.get("possession"), scene.at(25192))
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .events import player_possession
from .layers import Context, Layer, PerPlayer, register

# each measure's words, and whether the provider gives it at the possession's end too
MEASURES = {"overall_pressure": ("Pressure", True), "time_to_impact": ("Time to impact", True),
            "passing_option_ease": ("Option ease", True),
            "space_constraint": ("Space constraint", False),
            "reception_difficulty": ("Reception difficulty", False)}
# the provider's five bands, 1 the least constrained (upstream README, "Pressure and difficulty")
BANDS = {"overall_pressure": ("No pressure", "Low", "Medium", "High", "Very high")}
DIFFICULTY = ("Very easy", "Easy", "Medium", "Hard", "Very hard")
# the twelve EPV columns by the words of the table's header, under its heading's "EPV"
EPV = {"possession_epv_total": "Carry", "pass_epv_total": "Pass",
       "possession_epv_delta_for": "For, carry", "possession_epv_delta_against":
       "Against, carry", "possession_epv_for_start": "For, start",
       "possession_epv_for_end": "For, end", "possession_epv_against_start": "Against, start",
       "possession_epv_against_end": "Against, end", "pass_reception_epv_for":
       "For, reception", "pass_reception_epv_against": "Against, reception",
       "pass_epv_delta_for": "For, pass", "pass_epv_delta_against": "Against, pass"}
HEADING = "Pressure, options and EPV"
OPTIONS = ("n_passing_options", "n_passing_options_at_start", "n_passing_options_at_end",
           "n_passing_options_ahead", "n_passing_options_line_break",
           "n_passing_options_dangerous_not_difficult")


def held(ctx: Context) -> pd.Series | None:
    """The player possession under way at the frame (`trackviz.events.player_possession`); None
    between possessions."""
    return player_possession(ctx.events)


def _odds(ctx: Context, pp: pd.Series, column: str) -> float:
    """`column` as the first engagement of the possession `pp` carries it, one value on every
    engagement of a possession; NaN where none engaged him."""
    ev = ctx.scene.events if ctx.scene is not None else ctx.events
    on = ev[(ev["event_type"] == "on_ball_engagement")
            & (ev["associated_player_possession_event_id"] == pp.get("event_id"))]
    return float(on.sort_values("frame_start", kind="stable")[column].iloc[0]) if len(on) \
        else np.nan


def band(pp: pd.Series, measure: str, frame_id: int) -> int | None:
    """The 1-to-5 band of `measure` taken by `frame_id`: the start's, and the end's from the
    possession's last frame where the provider gives one; None where it is missing."""
    end = MEASURES[measure][1] and frame_id >= int(pp["frame_end"])
    v = pp.get(f"{measure}_{'end' if end else 'start'}_id")
    return None if v is None or pd.isna(v) else int(v)


@register
class Possession(Layer):
    """The pressure on the player on the ball as a ring in the pressure's red, and his row in the
    table beside the pitch: the options he had and the EPV asked for.

    pressure  the measure the ring and the band read: overall_pressure, time_to_impact,
              passing_option_ease, space_constraint or reception_difficulty
    epv       the EPV columns listed, by the provider's names (EPV), in order; () lists none
    options   the count of passing options listed (OPTIONS); None lists none
    odds      his chance of losing the ball and of a shot at his possession's start, as xLoss and
              xShot, which the provider writes on every engagement of the possession and nowhere
              else (pp. 52-53): empty where no defender engaged him; beside the pitch the two
              fit with no EPV column, epv=(), and with one or two the table outgrows its column
    """

    name = "possession"
    citation = ("SkillCorner's pressure and difficulty bands and expected possession value "
                "(upstream README at 4340d27), and its passing options (Dynamic Events "
                "specification, pp. 78-81)")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = False
    pinned_by = (
        "tests/test_possession.py::"
        "test_on_a_real_frame_the_ring_is_on_the_carrier_and_every_value_is_his_row",
        "tests/test_data_contract.py::"
        "test_every_match_ships_the_same_dynamic_events_columns_epv_included",
    )

    def __init__(self, pressure: str = "overall_pressure",
                 epv: Sequence[str] = ("possession_epv_total", "pass_epv_total"),
                 options: str | None = "n_passing_options", odds: bool = False) -> None:
        if pressure not in MEASURES:
            raise ValueError(f"pressure is one of {', '.join(MEASURES)}, not {pressure!r}")
        unknown = [c for c in epv if c not in EPV]
        if unknown:
            raise ValueError(f"epv names columns of {', '.join(EPV)}, not {', '.join(unknown)}")
        if options not in (None, *OPTIONS):
            raise ValueError(f"options is one of {', '.join(OPTIONS)} or None, not {options!r}")
        self.pressure, self.epv, self.options, self.odds = pressure, tuple(epv), options, odds

    def credit(self) -> str:
        return "Pressure, passing options and EPV by SkillCorner"

    def title(self, ctx: Context) -> str:
        if held(ctx) is None:
            return "No player on the ball at this moment"
        return "Pressure and options on the ball"

    def compute(self, ctx: Context) -> PerPlayer:
        words, _ = MEASURES[self.pressure]
        names = BANDS.get(self.pressure, DIFFICULTY)
        # band 1 to 5 as 0 to 1 of the ring's width: band 1 is 0, no ring, so the key lists four
        key = dict(zip(names[1:], (0.25, 0.5, 0.75, 1.0)))
        pp = held(ctx)
        if pp is None:
            return PerPlayer(values=pd.Series(dtype=float), style="pressure", key=key, vmax=1.0,
                             heading=words)
        level = band(pp, self.pressure, int(ctx.frame["frame_id"]))
        carrier = int(pp["player_id"])
        values = pd.Series({carrier: np.nan if level is None else (level - 1) / 4})
        cells: dict[str, object] = {}
        table: dict[str, str] = {}
        if self.options:
            cells["Options"], table["Options"] = float(pp.get(self.options, np.nan)), ".0f"
        for c in self.epv:
            cells[EPV[c]], table[EPV[c]] = float(pp.get(c, np.nan)), "+.1%"
        if self.odds:
            for name, col in (("xLoss", "xloss"), ("xShot", "xshot")):
                cells[name] = _odds(ctx, pp, f"{col}_player_possession_start")
                table[name] = ".0%"
        return PerPlayer(values=values, style="pressure", key=key, vmax=1.0,
                         heading=HEADING if table else words,
                         cells=pd.DataFrame(cells, index=[carrier]), table=table)
