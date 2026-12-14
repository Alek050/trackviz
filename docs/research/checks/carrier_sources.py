"""Who has the ball, by the tracking and by the events, on every match in `data/`.

The tracking names a player in possession per frame (`ball_poss_player_id`); the events give the
provider's player possessions, first touch to last (`player_possession`, frame_start to frame_end).
This counts the frames each names a carrier on, and how often the two name the same player where
both do. The 2D layer rings the events' carrier (`trackviz.viz.players`), as the 3D viewer's
offside layer reads the player on the ball.

    python docs/research/checks/carrier_sources.py
"""
import pandas as pd
from joblib import Parallel, delayed

from trackviz import cache
from trackviz.io.skillcorner import match_ids, read_events


def one(match_id: int) -> dict:
    frames = cache.load(match_id, "frames", columns=["frame_id", "ball_poss_player_id"])
    ev = read_events(match_id, columns=["event_type", "player_id", "frame_start", "frame_end"])
    owner = pd.Series(pd.NA, index=frames["frame_id"], dtype="Int64")
    for r in ev[ev["event_type"] == "player_possession"].itertuples():
        owner.loc[r.frame_start:r.frame_end] = r.player_id
    tracked = frames.set_index("frame_id")["ball_poss_player_id"].astype("Int64")
    both = tracked.notna() & owner.notna()
    return {"match": match_id, "tracking": int(tracked.notna().sum()),
            "events": int(owner.notna().sum()), "both": int(both.sum()),
            "same": int((tracked[both] == owner[both]).sum())}


rows = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(m) for m in match_ids()))
total = rows.sum(numeric_only=True)
print(rows.assign(share=(rows["same"] / rows["both"]).round(3)).to_string(index=False))
print(f"{len(rows)} matches: a carrier on {total['tracking']:,} frames by the tracking and "
      f"{total['events']:,} by the events; where both name one, the same player on "
      f"{total['same']:,} of {total['both']:,} ({total['same'] / total['both']:.1%})")
