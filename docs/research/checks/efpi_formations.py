"""EFPI on every match in `data/`, each choice `trackviz.formations` could default to, scored
against the provider's own `defensive_structure`. Exploratory: no sheet was fixed before it ran.
Per match and choice:

  changes   formation changes per minute of tracked play, per team
  flips     role changes per player and minute
  exact     at the frames of the provider's organised-defence events, the defending team's EFPI
            formation equals the provider's `defensive_structure` (digits only)
  back      the same, on the number in the last line alone
  thin_in   share of frames whose formation has two defenders or fewer in its last line, for the
  thin_out  team on the ball and for the one without it
  seconds   the variant's fit time

Templates: mplsoccer's (EFPI's default), Shaw-Glickman's, and "provider": the provider's own
structures that mplsoccer has, with mplsoccer's of 8 and 9 outfield players for a team a man down,
whose `exact` is optimistic since the vocabulary comes from the reference it is scored against.
Every: frame by frame, with change_threshold 0.2, per possession, per 2 s and 5 s window (EFPI's
own), and frame by frame then a centred mode over 1, 2 and 5 s (for drawing, like a centred
filter). Once per match, the share of frames in play (by the phases) where the team EFPI reads as
on the ball is the phases'. Each match's rows and each choice's formation per frame and team go
to OUT, a match skipped when its rows are there; a fit peaks near 3 GB, so workers are counted by
memory. `--report` prints the table by choice from OUT, and a figure of each team's formation
along the first half of 1996435 in six choices.

    python docs/research/checks/efpi_formations.py OUT --jobs 5
    python docs/research/checks/efpi_formations.py OUT --report
"""
import argparse
import os
import re
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

EVERY = (("frame", None), ("frame", 0.2), ("possession", None), ("2s", None), ("5s", None))
MODES_S = (1, 2, 5)
BASE = datetime(2000, 1, 1)


def digits(name: str) -> str:
    """mplsoccer's and Shaw-Glickman's names to their numbers: '343flat' -> '343'."""
    return re.sub(r"\D", "", str(name))


def provider_templates() -> list[str]:
    """The provider's structures over every match that mplsoccer has a template for, and
    mplsoccer's templates of 8 and 9 outfield players."""
    from mplsoccer import Pitch

    from trackviz.io import skillcorner as sc
    forms = [f for f in Pitch(pitch_type="secondspectrum", pitch_length=105,
                              pitch_width=68).formations if not f.isalpha()]
    s = pd.concat([sc.read_events(m, columns=["organised_defense", "defensive_structure"])
                   for m in sc.match_ids()])
    used = set(s.loc[(s["organised_defense"] == True)  # noqa: E712
                     & s["defensive_structure"].notna(), "defensive_structure"]
               .astype(int).astype(str))
    short = [f for f in forms if sum(map(int, digits(f))) < 10]
    return sorted(used & set(forms)) + short


def per_frame(model, frames, every: str) -> pd.DataFrame:
    """The fit's output as one row per frame and player: frame_id, id, team_id, position,
    formation; an aggregated fit spread over its frames by the same segments it builds."""
    import polars as pl
    out = model.output.filter(pl.col("id") != "ball")
    cols = ["id", "team_id", "position", "formation"]
    if every == "frame":
        return out.select(["frame_id", *cols]).to_pandas()
    if every == "possession":
        seg = frames.with_columns(
            ((pl.col("ball_owning_team_id") != pl.col("ball_owning_team_id").shift(1))
             | (pl.col("period_id") != pl.col("period_id").shift(1)))
            .fill_null(True).cast(pl.Int32).cum_sum().alias("possession_id"))
        return seg.join(out.select(["possession_id", *cols]), on="possession_id").select(
            ["frame_id", *cols]).to_pandas()
    key = f"{every}_id"
    seg = frames.with_columns(((pl.lit(BASE) + pl.col("timestamp")).dt.truncate(every)
                               - pl.lit(BASE)).dt.total_microseconds().alias(key))
    out = out.with_columns(pl.col(key).dt.total_microseconds())
    return seg.join(out.select(["period_id", "ball_owning_team_id", key, *cols]),
                    on=["period_id", "ball_owning_team_id", key]).select(
        ["frame_id", *cols]).to_pandas()


def centred_mode(values: pd.Series, frames: np.ndarray, width: int) -> np.ndarray:
    """The most frequent value in a centred window of `width` frames, the window cut at a gap in
    the frames (half-time), ties to the first category."""
    codes, cats = pd.factorize(values)
    k = len(cats)
    out = np.empty(len(codes), int)
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    for part in np.split(np.arange(len(codes)), breaks):
        c = codes[part]
        onehot = np.zeros((len(c) + 1, k), np.int32)
        np.add.at(onehot, (np.arange(1, len(c) + 1), c), 1)
        cum = onehot.cumsum(0)
        i = np.arange(len(c))
        lo, hi = np.maximum(i - width // 2, 0), np.minimum(i + width // 2 + 1, len(c))
        out[part] = (cum[hi] - cum[lo]).argmax(1)
    return np.asarray(cats)[out]


def smoothed(f: pd.DataFrame, width: int) -> pd.DataFrame:
    """Each team's formation and each player's role under a centred mode of `width` frames."""
    f = f.sort_values(["id", "frame_id"]).copy()
    f["position"] = np.concatenate([centred_mode(g["position"], g["frame_id"].to_numpy(), width)
                                    for _, g in f.groupby("id", sort=True)])
    teams = f.drop_duplicates(["frame_id", "team_id"]).sort_values(["team_id", "frame_id"])
    form = {t: dict(zip(g["frame_id"], centred_mode(g["formation"], g["frame_id"].to_numpy(),
                                                    width)))
            for t, g in teams.groupby("team_id")}
    f["formation"] = [form[t][fr] for t, fr in zip(f["team_id"], f["frame_id"])]
    return f


def score(f: pd.DataFrame, minutes: float, owner: pd.Series,
          org: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The measures of one variant's per-frame output, and its formation per frame and team."""
    f = f.sort_values(["id", "frame_id"])
    teams = f.drop_duplicates(["frame_id", "team_id"]).sort_values(["team_id", "frame_id"])
    changes = teams.groupby("team_id")["formation"].apply(
        lambda s: int((s != s.shift()).iloc[1:].sum()))
    flips = f.groupby("id")["position"].apply(lambda s: int((s != s.shift()).iloc[1:].sum()))
    d = teams.assign(formation=teams["formation"].map(digits))
    thin = d["formation"].str[0].astype(int).le(2)
    on = d["team_id"].to_numpy() == owner.reindex(d["frame_id"]).to_numpy()
    at = org.merge(d, on="frame_id")
    at = at[at["team_id"] != at["attacker"]]
    return {"changes_per_min": float(changes.mean() / minutes),
            "flips_per_player_min": float(flips.mean() / minutes),
            "exact": float((at["formation"] == at["structure"]).mean()),
            "back": float((at["formation"].str[0] == at["structure"].str[0]).mean()),
            "n_organised": len(at), "thin_in": float(thin[on].mean()),
            "thin_out": float(thin[~on].mean())}, teams[["frame_id", "team_id", "formation"]]


def one(match_id: int, out_dir: Path, provider: list[str]) -> list[dict]:
    from kloppy import skillcorner
    from unravel.soccer import KloppyPolarsDataset
    from unravel.soccer.models.formations.efpi import EFPI

    from trackviz import phases
    from trackviz.io import skillcorner as sc

    t0 = time.perf_counter()
    ds = skillcorner.load(meta_data=str(sc.match_file(match_id, "match.json")),
                          raw_data=str(sc.match_file(match_id, "tracking_extrapolated.jsonl")))
    pds = KloppyPolarsDataset(kloppy_dataset=ds)
    del ds
    load_s = time.perf_counter() - t0
    frames = (pds.data.select(["frame_id", "period_id", "timestamp", "ball_owning_team_id"])
              .unique().sort("frame_id"))
    fr = frames.to_pandas()
    minutes = len(fr) / sc.FPS / 60
    owner = fr.set_index("frame_id")["ball_owning_team_id"]

    ph = sc.read_phases(match_id)
    by_phase = phases.possession(fr[["frame_id"]], ph)["ball_poss_team_id"]
    in_play = by_phase.notna().to_numpy()
    possession = float((owner.astype(int).to_numpy()[in_play]
                        == by_phase.to_numpy()[in_play]).mean())

    ev = sc.read_events(match_id)
    org = ev[(ev["organised_defense"] == True) & ev["defensive_structure"].notna()]  # noqa: E712
    org = (org.assign(frame_id=org["frame_start"].astype(int),
                      structure=org["defensive_structure"].astype(int).astype(str),
                      attacker=org["team_id"].astype(int).astype(str))
           .drop_duplicates(["frame_id", "attacker"])[["frame_id", "attacker", "structure"]])

    rows, kept = [], []

    def record(name: str, f: pd.DataFrame, seconds: float) -> None:
        r, teams = score(f, minutes, owner, org)
        rows.append({"match": match_id, "variant": name, "minutes": minutes, "seconds": seconds,
                     "load_seconds": load_s, "possession": possession,
                     "n_in_play": int(in_play.sum()), **r})
        kept.append(teams.assign(variant=name))
        print(f"{match_id} {name}: {seconds:.1f} s", flush=True)

    for label, templates in (("mplsoccer", None), ("shaw-glickman", "shaw-glickman"),
                             ("provider", provider)):
        for every, threshold in EVERY:
            t = time.perf_counter()
            try:
                m = EFPI(dataset=pds).fit(every=every, change_threshold=threshold,
                                          formations=templates)
            except Exception as e:
                rows.append({"match": match_id, "variant": f"{label}|{every}|{threshold}",
                             "error": f"{type(e).__name__}: {str(e).splitlines()[0]}"})
                print(f"{match_id} {label}|{every}|{threshold}: FAILED {type(e).__name__}",
                      flush=True)
                continue
            f = per_frame(m, frames, every)
            record(f"{label}|{every}|{threshold}", f, time.perf_counter() - t)
            if every == "frame" and threshold is None:
                for s in MODES_S:
                    t = time.perf_counter()
                    g = smoothed(f, int(s * sc.FPS) + 1)
                    record(f"{label}|frame|mode {s} s", g, time.perf_counter() - t)
    pd.concat(kept).astype({"variant": "category", "formation": "category",
                            "team_id": "category"}).to_parquet(
        out_dir / f"formations_{match_id}.parquet", index=False)
    return rows


def report(out: Path) -> None:
    """The table by choice, each one's mean over matches and teams, the fits that failed, the
    possession against the phases, and the first half of 1996435 as a figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    rows = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("rows_*.parquet"))])
    print(f"{rows['match'].nunique()} matches")
    if "error" in rows:
        bad = rows[rows["error"].notna()]
        print(f"failed fits: {len(bad)}")
        print(bad[["match", "variant", "error"]].to_string(index=False))
        rows = rows[rows["error"].isna()]
    cols = ["changes_per_min", "flips_per_player_min", "exact", "back", "thin_in", "thin_out"]
    by = rows.groupby("variant")[cols].mean()
    by["n_organised"] = rows.groupby("variant")["n_organised"].sum().astype(int)
    by["matches"] = rows.groupby("variant")["match"].nunique()
    print(by.sort_values("exact", ascending=False).to_string(float_format=lambda v: f"{v:.3f}"))
    pos = rows.drop_duplicates("match")[["match", "possession", "n_in_play"]]
    print(f"\npossession EFPI reads against the phases', frames in play: "
          f"{np.average(pos['possession'], weights=pos['n_in_play']):.1%} of "
          f"{int(pos['n_in_play'].sum()):,}; by match {pos['possession'].min():.1%} to "
          f"{pos['possession'].max():.1%}")
    f = pd.read_parquet(out / "formations_1996435.parquet")
    f = f[f["frame_id"] < 28000]           # the first half: the second starts near 28030
    show = ["mplsoccer|frame|None", "mplsoccer|frame|mode 2 s", "mplsoccer|frame|0.2",
            "mplsoccer|5s|None", "mplsoccer|possession|None", "shaw-glickman|frame|None"]
    fig, axes = plt.subplots(len(show), 1, figsize=(13, 2.0 * len(show)), sharex=True)
    for ax, v in zip(axes, show):
        g = f[f["variant"] == v]
        top = g["formation"].value_counts().head(8).index.tolist()
        for k, (team, t) in enumerate(g.groupby("team_id", observed=True)):
            y = t["formation"].astype(str).map({n: i for i, n in enumerate(top)}).fillna(len(top))
            ax.scatter(t["frame_id"] / 600, y + 0.18 * (k - 0.5), s=0.4, label=str(team))
        ax.set_yticks(range(len(top) + 1), top + ["other"], fontsize=7)
        ax.set_title(v, fontsize=9, loc="left")
    axes[0].legend(markerscale=12, fontsize=7, loc="upper right")
    axes[-1].set_xlabel("minutes from kick-off")
    fig.tight_layout()
    fig.savefig(out / "formation_half_1996435.png", dpi=110)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        report(a.out)
        return
    from trackviz.io import skillcorner as sc
    a.out.mkdir(parents=True, exist_ok=True)
    provider = provider_templates()
    print(f"provider templates ({len(provider)}): {' '.join(provider)}", flush=True)
    ids = sc.match_ids()
    done = {int(f.stem.split("_")[1]) for f in a.out.glob("rows_*.parquet")}
    todo = [m for m in ids if m not in done]
    t0 = time.perf_counter()

    def run(m: int) -> None:
        pd.DataFrame(one(m, a.out, provider)).to_parquet(a.out / f"rows_{m}.parquet",
                                                         index=False)

    Parallel(n_jobs=a.jobs)(delayed(run)(m) for m in todo)
    print(f"{len(todo)} matches in {time.perf_counter() - t0:.1f} s with {a.jobs} jobs")


if __name__ == "__main__":
    main()
