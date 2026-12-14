"""Each team's formation and each player's role in it, on every frame: unravelsports' EFPI
(Bekkers 2025), read through kloppy's SkillCorner reader.

EFPI stretches every formation template to the box a team's outfield players take and keeps the
one they fill at the least total distance, by optimal assignment; each player takes the name of
the slot he fills (RCB, CAM, ST). It fits the team on the ball and the one without it apart, on a
frame or on positions averaged over a stretch. Its input is unravelsports' dataset of a match as
kloppy reads it, oriented to the team on the ball, whose ball owner is the tracking's own, filled
by nearness to the ball where the tracking names none; no frame or player is left out by the
detection flags. The layer says with the ball or without it from the phases of play, as the block
does (`trackviz.scene.Scene.in_possession`): EFPI's ball owner parts from them on a share of the
frames in play (docs/research/checks/efpi_formations.py), and a team's formation does not depend
on it, which only orients the templates.

The defaults are measured on every match against the provider's own `defensive_structure` on its
organised defences (docs/research/checks/efpi_formations.py): mplsoccer's templates, EFPI's own,
and positions averaged over 5 s windows, EFPI's `every="5s"`, which changes formation far less
often than a frame-by-frame fit, for a little more agreement. Any of EFPI's choices is a keyword.
A formation's name moves often under every choice; the number in its last line is what holds.

unravelsports is MPL-2.0, imported and never copied. Needs the `models` and `kloppy` extras. The
fit of a match is cached per match and choice beside the other tables (`trackviz.cache`).

    python -m trackviz.formations --jobs 5
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from . import cache
from .config import cache_dir
from .io import skillcorner as sc
from .io.skillcorner import Root
from .layers import Context, Layer, Mark, Marks, PerPlayer, register

VERSION = 1
EVERY, TEMPLATES = "5s", None
COLUMNS = ["frame_id", "player_id", "team_id", "position", "formation"]
_BASE = datetime(2000, 1, 1)


def _key(every: str, formations: str | list[str] | None, threshold: float | None) -> str:
    """A fit's choices as a file name's part."""
    t = "mplsoccer" if formations is None else (
        formations if isinstance(formations, str) else "+".join(formations))
    return re.sub(r"[^A-Za-z0-9+.-]", "-", f"{every}_{t}_{threshold}")


def path(match_id: int | str, every: str = EVERY, formations: str | list[str] | None = TEMPLATES,
         threshold: float | None = None, root: Root = None) -> Path:
    """Where one match's fit with those choices is cached."""
    return cache_dir(root) / (f"formations_{match_id}_v{VERSION}_"
                              f"{_key(every, formations, threshold)}.parquet")


def fit(match_id: int | str, every: str = EVERY, formations: str | list[str] | None = TEMPLATES,
        threshold: float | None = None, root: Root = None) -> pd.DataFrame:
    """EFPI over one match, a row per frame and player (COLUMNS): `every` "frame", "possession",
    "period" or a window such as "5s"; `formations` mplsoccer's templates (None), "shaw-glickman"
    or a list of names; `threshold` EFPI's `change_threshold`. An aggregated fit is spread over
    the frames of each stretch it builds."""
    import polars as pl
    from kloppy import skillcorner
    from unravel.soccer import KloppyPolarsDataset
    from unravel.soccer.models.formations.efpi import EFPI

    ds = skillcorner.load(meta_data=str(sc.match_file(match_id, "match.json", root)),
                          raw_data=str(sc.match_file(match_id, "tracking_extrapolated.jsonl",
                                                     root)))
    data = KloppyPolarsDataset(kloppy_dataset=ds)
    model = EFPI(dataset=data).fit(every=every, formations=formations, change_threshold=threshold)
    out = model.output.filter(pl.col("id") != "ball")
    cols = ["id", "team_id", "position", "formation"]
    frames = data.data.select(["frame_id", "period_id", "timestamp",
                               "ball_owning_team_id"]).unique().sort("frame_id")
    if every == "frame":
        rows = out.select(["frame_id", *cols])
    elif every == "possession":
        # EFPI's own stretches: frames in a row with one team on the ball, within a period
        seg = frames.with_columns(
            ((pl.col("ball_owning_team_id") != pl.col("ball_owning_team_id").shift(1))
             | (pl.col("period_id") != pl.col("period_id").shift(1)))
            .fill_null(True).cast(pl.Int32).cum_sum().alias("possession_id"))
        rows = seg.join(out.select(["possession_id", *cols]), on="possession_id")
    else:
        key = "period_id" if every == "period" else f"{every}_id"
        on = ["period_id", "ball_owning_team_id"] + ([key] if every != "period" else [])
        seg = frames if every == "period" else frames.with_columns(
            ((pl.lit(_BASE) + pl.col("timestamp")).dt.truncate(every) - pl.lit(_BASE))
            .dt.total_microseconds().alias(key))
        if every != "period":
            out = out.with_columns(pl.col(key).dt.total_microseconds())
        rows = seg.join(out.select([*on, *cols]), on=on)
    df = rows.select(["frame_id", *cols]).to_pandas()
    df = df.rename(columns={"id": "player_id"}).astype({"player_id": "int64", "team_id": "int64",
                                                        "frame_id": "int64"})
    return df.sort_values(["frame_id", "player_id"], ignore_index=True)[COLUMNS]


def build(match_id: int | str, root: Root = None, **choices: object) -> dict:
    """Fit one match and cache it; returns what it wrote, for the log."""
    t0 = time.perf_counter()
    target = path(match_id, root=root, **choices)
    source = cache.stamp(_sources(match_id, root))
    df = fit(match_id, root=root, **choices)
    cache.write(df.astype({"position": "category", "formation": "category"}), target, source)
    return {"match_id": int(match_id), "rows": len(df), "seconds": round(time.perf_counter() - t0,
                                                                           1)}


def build_all(match_ids: list[int] | None = None, jobs: int = 1, root: Root = None,
              **choices: object) -> pd.DataFrame:
    """Every match, or those given, one per worker: a match's fit holds the whole match read by
    kloppy at once, so workers are counted by memory, not by cores."""
    ids = sc.match_ids(root) if match_ids is None else list(match_ids)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=jobs)(delayed(build)(m, root, **choices) for m in ids)
    return pd.DataFrame(rows)


def load(match_id: int | str, root: Root = None, **choices: object) -> pd.DataFrame:
    """One match's fit, built on first use and rebuilt when its source files change."""
    target = path(match_id, root=root, **choices)
    if not cache.fresh(target, _sources(match_id, root)):
        build(match_id, root, **choices)
    return pd.read_parquet(target).astype({"position": str, "formation": str})


def _sources(match_id: int | str, root: Root = None) -> dict[str, Path]:
    return {s: sc.match_file(match_id, s, root) for s in ("match.json",
                                                          "tracking_extrapolated.jsonl")}


def named(formation: str) -> str:
    """A template's name as a coach writes it: 4231 as 4-2-3-1, 343flat as 3-4-3 flat."""
    digits, rest = re.match(r"(\d*)(.*)", formation).groups()
    return "-".join(digits) + (f" {rest}" if rest else "")


@lru_cache(maxsize=256)
def lines(formation: str, length: float = 105.0, width: float = 68.0) -> list[list[str]]:
    """A template's lines, back to front: its outfield roles grouped by their depth in
    mplsoccer's formation."""
    from mplsoccer import Pitch
    slots = [p for p in Pitch(pitch_type="secondspectrum", pitch_length=length,
                              pitch_width=width).get_formation(formation) if p.name != "GK"]
    depths = sorted({round(p.x, 1) for p in slots})
    return [[p.name for p in slots if round(p.x, 1) == d] for d in depths]


@register
class Formations(Layer):
    """Each team's formation as the lines of its template, the players of each line joined
    across the pitch in the team's shirt and named in the legend with the formation, with the
    ball or without it; and one team's outfield roles in a table beside the pitch, back to front,
    and over its players when the figure asks for words (`tags=`).

    team         whose roles the table lists: "without" the ball (the block's), "with", "home"
                 or "away"; on a frame out of play, "without" and "with" fall to the home team
    every, formations, threshold
                 EFPI's choices (`fit`)
    """

    name = "formations"
    citation = ("Bekkers (2025), Expected Formation Positioning Inference, through unravelsports "
                "1.2.1's EFPI on kloppy's SkillCorner reader")
    licence = "MPL-2.0"
    verdict = "WRAP"
    provenance = "derived"
    recomputes = False
    pinned_by = (
        "tests/test_formations.py::test_a_frame_s_formation_and_roles_are_unravelsports_own",
    )

    def __init__(self, team: str = "without", every: str = EVERY,
                 formations: str | list[str] | None = TEMPLATES,
                 threshold: float | None = None) -> None:
        if team not in ("without", "with", "home", "away"):
            raise ValueError(f"team is 'without', 'with', 'home' or 'away', not {team!r}")
        self.team = team
        self.choices = {"every": every, "formations": formations, "threshold": threshold}
        self._fits: dict[int, pd.DataFrame] = {}

    def credit(self) -> str:
        return "Formations and roles by unravelsports' EFPI"

    def title(self, ctx: Context) -> str:
        if self._at(ctx).empty:
            return "No formation read on this frame"
        return "Formations and roles"

    def compute(self, ctx: Context) -> tuple[Marks, PerPlayer]:
        at = self._at(ctx)
        side = {v: k for k, v in ctx.match.team_ids.items()}
        at = at[at["player_id"].isin(ctx.players["player_id"])].assign(
            side=at["team_id"].map(side))
        xy = ctx.players.set_index("player_id")[["x", "y"]]
        on = ctx.scene.in_possession(int(ctx.frame["frame_id"])) if ctx.scene else None
        marks, order = [], []
        for s, g in at.groupby("side", sort=False):
            form = g["formation"].iloc[0]
            words = (f"{ctx.match.sheet[f'{s}_team']['short_name']} {named(form)}"
                     + ("" if on is None else " with the ball" if ctx.match.team_ids[s] == on
                        else " without it"))
            role = dict(zip(g["position"], g["player_id"]))
            rows = lines(form, ctx.match.pitch_length, ctx.match.pitch_width)
            for row in rows:
                ids = [role[r] for r in row if r in role]
                if len(ids) > 1:
                    pts = xy.loc[ids].to_numpy(float)
                    marks.append(Mark("line", pts[np.argsort(pts[:, 1])], team=s, text=words))
            order += [(r, s) for row in rows for r in row]
        mine = self._side(ctx, on)
        # the keeper is always GK: the table lists the outfield roles
        roles = at[(at["side"] == mine) & (at["position"] != "GK")].set_index(
            "player_id")["position"]
        # back to front: the panel lists a value's rows highest first
        ranks = list(dict.fromkeys(r for r, s in reversed(order) if s == mine))
        values = pd.Series(pd.Categorical(roles, categories=ranks, ordered=True),
                           index=roles.index)
        team = ctx.match.sheet[f"{mine}_team"]["short_name"]
        return (Marks(marks=tuple(marks), style="kit", heading="Formations"),
                PerPlayer(values=values, cells=pd.DataFrame({"Role": roles.astype(str)}),
                          table={"Role": ""}, style="neutral", heading=f"Roles, {team}"))

    def _side(self, ctx: Context, on: int | None) -> str:
        """The side whose roles the table lists."""
        if self.team in ("home", "away"):
            return self.team
        if on is None:
            return "home"
        holder = next(s for s, t in ctx.match.team_ids.items() if t == on)
        return holder if self.team == "with" else "away" if holder == "home" else "home"

    def _at(self, ctx: Context) -> pd.DataFrame:
        """The fit's rows at the context's frame, the match's fit read once per layer."""
        mid = ctx.match.match_id
        if mid not in self._fits:
            self._fits[mid] = load(mid, **self.choices).set_index("frame_id")
        f = self._fits[mid]
        frame = int(ctx.frame["frame_id"])
        return f.loc[[frame]].reset_index() if frame in f.index else f.iloc[:0].reset_index()


def main() -> None:
    """Fit and cache every match, for `python -m trackviz.formations`."""
    p = argparse.ArgumentParser(description="Cache EFPI's formations for every match.")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--root")
    a = p.parse_args()
    t0 = time.perf_counter()
    report = build_all(jobs=a.jobs, root=a.root)
    print(report.to_string(index=False))
    print(f"{len(report)} matches in {time.perf_counter() - t0:.1f} s with {a.jobs} jobs")


if __name__ == "__main__":
    main()
