"""What the block layer reads, measured on every match in `data/` (`trackviz.block`).

The provider's phases give each team's width and length at the phase's start and end
(`team_*_possession_width_*` and `_length_*`), and its specification does not say how they are
measured. This sets them against the team's extent in the tracking on that frame, across the pitch
for the width and along it for the length, with the goalkeeper and without him: the median gap,
and the share within 0.5 m.

The block's team is the one out of possession in the phase under way. The tracking names a team
in possession per frame too (`ball_poss_team_id`); this counts the tracked frames in play where
both name a team and they part, which is how often the block would change teams if it read the
tracking.

    python docs/research/checks/block_sources.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from trackviz import cache, phases
from trackviz.io.skillcorner import match_ids, read_match, read_phases


def one(match_id: int) -> tuple[pd.DataFrame, dict]:
    match = read_match(match_id)
    ph = read_phases(match_id)
    frames = cache.load(match_id, "frames")
    players = cache.load(match_id, "players", columns=["frame_id", "player_id", "team", "x", "y"])
    keepers = set(match.roster.player_id[match.roster.position == "GK"])
    side = {v: k for k, v in match.team_ids.items()}
    at = dict(tuple(players.groupby("frame_id")))
    rows = []
    for r in ph.itertuples():
        other = next(v for v in match.team_ids.values() if v != r.team_in_possession_id)
        for end in ("start", "end"):
            f = getattr(r, f"frame_{end}")
            if pd.isna(f) or int(f) not in at:
                continue
            for who, team in (("out_of", other), ("in", r.team_in_possession_id)):
                t = at[int(f)][at[int(f)].team == side[int(team)]]
                field = t[~t.player_id.isin(keepers)]
                rows.append({"width": getattr(r, f"team_{who}_possession_width_{end}"),
                             "length": getattr(r, f"team_{who}_possession_length_{end}"),
                             "width_keeper": np.ptp(t.y), "width_outfield": np.ptp(field.y),
                             "length_keeper": np.ptp(t.x), "length_outfield": np.ptp(field.x)})
    by_phase = phases.possession(frames, ph)["ball_poss_team_id"].to_numpy()
    tracked = frames["frame_id"].isin(at).to_numpy() & pd.notna(by_phase)
    by_tracking = frames["ball_poss_team_id"].to_numpy()
    both = tracked & pd.notna(by_tracking)
    return pd.DataFrame(rows), {"match": match_id, "both": int(both.sum()),
                                "part": int((both & (by_phase != by_tracking)).sum())}


got = Parallel(n_jobs=-1)(delayed(one)(m) for m in match_ids())
ends = pd.concat([g[0] for g in got], ignore_index=True).dropna(subset=["width", "length"])
print(f"{len(ends):,} phase ends of both teams with the provider's width and length")
for measure in ("width", "length"):
    for team in ("keeper", "outfield"):
        gap = (ends[f"{measure}_{team}"] - ends[measure]).abs()
        print(f"  {measure} against the team's extent, {team}: median gap {gap.median():.2f} m, "
              f"within 0.5 m on {(gap < 0.5).mean():.1%}")
part = pd.DataFrame([g[1] for g in got])
share = part["part"] / part["both"]
print(f"the team in possession by the phases and by the tracking part on {part['part'].sum():,} of "
      f"{part['both'].sum():,} tracked frames in play where both name one "
      f"({part['part'].sum() / part['both'].sum():.1%}; {share.min():.1%} to {share.max():.1%} "
      f"by match)")
