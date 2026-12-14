"""Passing options as SkillCorner reads them, drawn as the 3D viewer draws them: a lane from the
player on the ball to each team-mate the provider's receiver model rates a likely target, score
above 0.6 for at least 0.3 s, plus any player actually targeted (Dynamic Events specification,
p. 7).

Positions come from the tracking at the frame and values from the events: xThreat, xPass and the
score are the provider's stamps, taken at the pass if one was played and else at
peak_passing_option_frame (p. 69). An option lives from its frame_start to its frame_end, and at
least HOLD frames, as the viewer holds it. Each lane is as wide as its xThreat against the 99th
percentile of every option in the matches present (`xthreat_scale`), to the power POWER so the weak
options stay thin, and as solid as its xPass; the live option with the highest xPass is edged in
the accent's green and the one with the highest xThreat in the pressure's red, half and half when
one option is both, as the legend keys them, and each edged option carries its words as its label
(EDGE_WORDS), which the renderer sets by its receiver when the figure asks for words (`tags=`),
since the two colours alone do not tell a colour-blind reader which is which. Each option's
xThreat, xPass and expected completion (xC) of a pass from the ball towards it, accessible-space's
(`trackviz.accessible_space.completion`), go in the output's table as xT, xPass and xC, for the
panel beside the pitch to list (`trackviz.viz.per_pair.panel`), so the pitch keeps only the lanes.

The provider's values are its own, and the legend says so. On a moved frame they are not offered:
each lane then carries the xC alone, MOVED_VALUE wide and as solid as its xC, the highest edged in
green.

The rest of what the provider gives an option is a keyword each, off by default: `moment` draws a
lane at full strength on its peak_passing_option_frame and at MOMENT_FADE of it before and after;
`thresholds` names the provider flag (dangerous, difficult_pass_target or
predicted_passing_option) that fills an arrowhead at the lane's end, hollow where it does not
hold; `outcome` rings the targeted option's player and adds an Outcome column, "Received",
"Targeted" or "Not used", as a run's says what came of it; `line_breaks` badges each lane with
the furthest line it breaks, through or around; `runs` adds a Run column, the off-ball run that
made the option.

    (lanes, *rest) = layers.run(layers.get("passing_options", outcome=True), scene.at(28183))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cache
from .config import cache_dir
from .io import skillcorner as sc
from .io.skillcorner import Root
from .layers import Context, Layer, Mark, Marks, Output, PerPair, PerPlayer, register

HOLD = 8                 # frames an option stays on after it starts (page.html:1453)
POWER = 0.75             # the viewer's lane: xThreat over the 99th percentile, to this power
# set by eye: a lane's width on a moved frame, where no xThreat is offered; the strength a lane
# keeps away from its passing moment; an arrowhead's length and width, and its tip's distance short
# of the option's point, out past a 2.6 m token
MOVED_VALUE, MOMENT_FADE = 0.5, 0.4
HEAD_M, HEAD_GAP_M = (1.2, 0.9), 1.5
LINES = {"first": "First line", "second_last": "Second-last line", "last": "Last line"}
KEY_XT = (0.01, 0.05, 0.10)  # the xThreat of the lanes the legend keys a width by, as the viewer
# an edge's words, in the legend and, asked, by its receiver; the viewer's legend says the same
EDGE_WORDS = {"accent": "Safest", "pressure": "Most dangerous",
              "accent|pressure": "Safest and most dangerous"}
# an option or a run the passer did not look for, in a word that keeps a table inside the narrowest
# column beside the pitch: "Not targeted" made the runs' table 197.8 pt wide against its 187.2
NOT_TARGETED = "Not used"
FLAGS = ("dangerous", "difficult_pass_target", "predicted_passing_option")
VERSION = 1


def xthreat_scale(root: Root = None) -> float:
    """The 99th percentile of xThreat over every passing option of the matches present, the
    viewer's yardstick for a lane's width, cached and recomputed when an event file changes."""
    target = cache_dir(root) / f"xthreat_scale_v{VERSION}.parquet"
    files = {str(m): sc.match_file(m, "dynamic_events.csv", root) for m in sc.match_ids(root)}
    if cache.fresh(target, files):
        return float(pd.read_parquet(target)["p99"].iat[0])
    parts = []
    for m in sc.match_ids(root):
        ev = sc.read_events(m, columns=["event_type", "xthreat"], root=root)
        parts.append(ev.loc[ev["event_type"] == "passing_option", "xthreat"].dropna())
    xt = pd.concat(parts).to_numpy(float)
    p99 = float(np.percentile(xt, 99))
    cache.write(pd.DataFrame({"p99": [p99], "options": [len(xt)]}), target, cache.stamp(files))
    return p99


def flag(r: pd.DataFrame, col: str) -> np.ndarray:
    """A provider's flag of each row as booleans, False where it is missing or the column is."""
    if col not in r:
        return np.zeros(len(r), bool)
    return r[col].astype("boolean").fillna(False).to_numpy(bool)


def outcome(r: pd.DataFrame) -> np.ndarray:
    """What came of each option or run, in words: "Received", "Targeted" or NOT_TARGETED."""
    return np.where(flag(r, "received"), "Received",
                    np.where(flag(r, "targeted"), "Targeted", NOT_TARGETED))


def live(ctx: Context) -> pd.DataFrame:
    """The passing options on at the frame, each from its start to its end and at least HOLD
    frames, whose player and player on the ball are both on the frame."""
    ev = ctx.scene.events if ctx.scene is not None else ctx.events
    if ev.empty or "event_type" not in ev:
        return ev.iloc[:0]
    t = int(ctx.frame["frame_id"])
    o = ev[ev["event_type"] == "passing_option"]
    o = o[(o["frame_start"] <= t) & (t <= np.maximum(o["frame_end"], o["frame_start"] + HOLD))]
    on = set(ctx.players["player_id"])
    return o[o["player_id"].isin(on) & o["player_in_possession_id"].isin(on)]


@register
class PassingOptions(Layer):
    """The passing options at the frame as one PerPair of lanes, and what the keywords add.

    xc           the expected completion of each option, accessible-space's, as the table's xC
    edges        the safest and the most dangerous option edged in green and red
    moment       full strength on the option's passing moment, faded before and after
    thresholds   the provider flag that fills an arrowhead (dangerous, difficult_pass_target,
                 predicted_passing_option), hollow where it does not hold; None draws no heads
    outcome      the targeted option's player ringed, and an Outcome column, "Received",
                 "Targeted" or "Not used"
    line_breaks  a badge on each lane: the furthest line it breaks, through or around
    runs         a Run column, the off-ball run that made the option
    scale        xThreat's 99th percentile, the widest lane; `xthreat_scale` of the data when None
    causal       the velocities the xC reads; False takes the centred ones
    """

    name = "passing_options"
    citation = ("SkillCorner's passing options with their xThreat and xPass (Dynamic Events "
                "specification, pp. 7, 67-69); the completion of a pass, accessible-space 2.1.1's")
    licence = "MIT"
    verdict = "PROVIDER"
    provenance = "provider model"
    recomputes = True
    pinned_by = (
        "tests/test_passing_options.py::"
        "test_each_lane_is_as_wide_as_its_threat_and_as_solid_as_its_xpass",
        "tests/test_data_contract.py::test_option_values_are_filled_in_every_match",
    )

    def __init__(self, xc: bool = True, edges: bool = True, moment: bool = False,
                 thresholds: str | None = None, outcome: bool = False, line_breaks: bool = False,
                 runs: bool = False, scale: float | None = None, causal: bool = True) -> None:
        if thresholds not in (None, *FLAGS):
            raise ValueError(f"thresholds is one of {', '.join(FLAGS)} or None, not "
                             f"{thresholds!r}")
        self.xc, self.edges, self.moment = xc, edges, moment
        self.thresholds, self.outcome, self.line_breaks, self.runs = (thresholds, outcome,
                                                                       line_breaks, runs)
        self.scale, self.causal = scale, causal

    def credit(self) -> str:
        return "Passing options, xThreat and xPass by SkillCorner" + (
            ", xC by accessible-space" if self.xc else "")

    def credit_on(self, ctx: Context) -> str:
        if not ctx.moved:
            return self.credit()
        return "Passing options by SkillCorner" + (", xC by accessible-space" if self.xc else "")

    def title(self, ctx: Context) -> str:
        if live(ctx).empty:
            return "No passing options at this moment"
        return "Passing options"

    def absent(self, ctx: Context) -> tuple[str, ...]:
        """On a moved frame: the provider's two values, and its flags and outcomes where a keyword
        asked for them."""
        if not ctx.moved or live(ctx).empty:
            return ()
        asked = self.thresholds or self.outcome or self.line_breaks or self.runs
        return ("xT and xPass by SkillCorner",) + (
            ("SkillCorner's flags and outcomes",) if asked else ())

    def compute(self, ctx: Context) -> tuple[Output, ...]:
        o = live(ctx).reset_index(drop=True)
        if o.empty:
            empty = {c: pd.Series(dtype=float) for c in ("from_id", "to_id", "value")}
            return (PerPair(pairs=pd.DataFrame(empty), style="options"),)
        moved = bool(ctx.moved)
        xc = self._completion(ctx, o) if (self.xc or moved) else np.full(len(o), np.nan)
        key: dict[str, float] = {}
        if moved:
            value, strength = np.full(len(o), MOVED_VALUE), xc
        else:
            scale = xthreat_scale() if self.scale is None else self.scale
            value = np.clip(o["xthreat"].to_numpy(float) / scale, 0, 1) ** POWER
            key = {f"xT {x:.2f}": float(min(x / scale, 1.0) ** POWER) for x in KEY_XT}
            strength = o["xpass_completion"].to_numpy(float)
            if self.moment:
                peak = o["peak_passing_option_frame"].to_numpy() == int(ctx.frame["frame_id"])
                strength = strength * np.where(peak, 1.0, MOMENT_FADE)
        safe, threat = self._best(o, xc, moved)
        pairs = pd.DataFrame({"from_id": o["player_in_possession_id"].astype(int).to_numpy(),
                              "to_id": o["player_id"].astype(int).to_numpy(), "value": value,
                              "strength": strength})
        if self.edges:
            pairs["edge"] = [("accent|pressure" if s and r else "accent" if s else
                              "pressure" if r else "") for s, r in zip(safe, threat)]
            pairs["label"] = [EDGE_WORDS.get(e, "") for e in pairs["edge"]]
        table = self._table(pairs, o, xc, moved)
        out: list[Output] = [PerPair(pairs=pairs, style="options", table=table, key=key)]
        out += self._extras(ctx, o, moved)
        return tuple(out)

    def _table(self, pairs: pd.DataFrame, o: pd.DataFrame, xc: np.ndarray,
               moved: bool) -> dict[str, str]:
        """The values a panel lists per option, added to `pairs` as columns, and their formats:
        xT and xPass, the provider's, which a moved frame does not offer; xC where it was
        computed; and Outcome and Run where the keywords ask for them."""
        table = {}
        if not moved:
            pairs["xT"], pairs["xPass"] = (o[c].to_numpy(float)
                                           for c in ("xthreat", "xpass_completion"))
            table |= {"xT": ".3f", "xPass": ".0%"}
        if np.isfinite(xc).any():
            pairs["xC"], table["xC"] = xc, ".0%"
        if not moved and self.outcome:
            pairs["Outcome"], table["Outcome"] = outcome(o), ""
        if not moved and self.runs:
            run = (o["associated_off_ball_run_subtype"] if "associated_off_ball_run_subtype" in o
                   else pd.Series(None, index=o.index, dtype=object))
            pairs["Run"] = [r.replace("_", " ").capitalize() if isinstance(r, str) else ""
                            for r in run]
            table["Run"] = ""
        return table

    def _completion(self, ctx: Context, o: pd.DataFrame) -> np.ndarray:
        """Each option's xC, from the ball towards its player, for the team of its player on the
        ball, that player left out of the race."""
        from .accessible_space import completion
        at = ctx.players.set_index("player_id")
        xc = np.full(len(o), np.nan)
        for passer, rows in o.groupby("player_in_possession_id").groups.items():
            p = int(passer)
            targets = at.loc[o.loc[rows, "player_id"], ["x", "y"]].to_numpy(float)
            xc[np.asarray(rows)] = completion(ctx, targets, str(at.at[p, "team"]), p,
                                              self.causal)
        return xc

    @staticmethod
    def _best(o: pd.DataFrame, xc: np.ndarray, moved: bool) -> tuple[np.ndarray, np.ndarray]:
        """Which option is the safest, by xPass (by xC on a moved frame), and which the most
        dangerous, by xThreat, which a moved frame does not offer."""
        sure = xc if moved else o["xpass_completion"].to_numpy(float)
        safe = np.zeros(len(o), bool)
        threat = np.zeros(len(o), bool)
        if np.isfinite(sure).any():
            safe[int(np.nanargmax(sure))] = True
        xt = o["xthreat"].to_numpy(float)
        if not moved and np.isfinite(xt).any():
            threat[int(np.nanargmax(xt))] = True
        return safe, threat

    def _extras(self, ctx: Context, o: pd.DataFrame, moved: bool) -> list[Output]:
        """The arrowheads, the targeted rings and the line-break badges the keywords ask for; the
        provider's flags and outcomes are not offered on a moved frame."""
        if moved:
            return []
        at = ctx.players.set_index("player_id")[["x", "y"]]
        a = at.loc[o["player_in_possession_id"]].to_numpy(float)
        b = at.loc[o["player_id"]].to_numpy(float)
        u = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
        out: list[Output] = []
        if self.thresholds:
            heads = []
            for tip_at, d, flag in zip(b, u, o[self.thresholds].fillna(False).astype(bool)):
                n = np.array([-d[1], d[0]])
                tip = tip_at - d * HEAD_GAP_M
                back = tip - d * HEAD_M[0]
                tri = np.array([tip, back + n * HEAD_M[1] / 2, back - n * HEAD_M[1] / 2])
                heads.append(Mark("polygon", tri) if flag else
                             Mark("line", np.vstack([tri, tri[:1]])))
            out.append(Marks(marks=tuple(heads), style="options"))
        if self.outcome:
            hit = o.loc[o["targeted"].fillna(False).astype(bool), "player_id"].astype(int)
            out.append(PerPlayer(values=pd.Series(True, index=hit.to_numpy()), style="options"))
        if self.line_breaks:
            broken = o["furthest_line_break"].to_numpy(object)
            kind = o["furthest_line_break_type"].to_numpy(object)
            badges = [Mark("label", ((a[i] + b[i]) / 2)[None],
                           text=f"{LINES[broken[i]]}, {kind[i]}")
                      for i in range(len(o)) if broken[i] in LINES]
            out.append(Marks(marks=tuple(badges), style="options"))
        return out
