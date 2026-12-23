"""A TRACAB skeletal minute as one 3D page: MHR's body posed straight from the 21 points in the
browser, with no fitting, so the page plays a whole match as fast as it plays a minute.

    python docs/prototypes/tracab3d/build.py MATCH.parquet                  # the first minute
    python docs/prototypes/tracab3d/build.py MATCH.parquet --start 1312000 --seconds 30
    python docs/prototypes/tracab3d/build.py MATCH.parquet --kits kits.json

The match's metadata file (TRACAB XML or JSON, as databallpy reads it) is found next to the
skeletons, or named with --meta: it gives the frame rate, the halves, the team names and the
players' names. The kits come from KITS, each field replaceable from a JSON file of the same shape
(--kits; kits.example.json shows one): shirt pattern and colours, shorts, socks, boots, the print
on the back, the keepers' kit and gloves, the officials', and skin tones.

The page, tracab3d.html by default, is written next to this script and stays out of git: it
carries the provider's data. It inlines the window's points (int16, 2 mm steps, gzipped) and MHR's
mesh at LOD 3 (lodN.fbx from MHR's release, Apache-2.0), which three.js's FBXLoader reads. The
release archive is the one trackviz.avatar uses, in the same cache; it is downloaded once (199 MB)
and checked against its hash. Nothing here needs torch or pymomentum, so it runs on any machine.
"""
import argparse
import base64
import copy
import gzip
import hashlib
import json
import os
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from trackviz.io import tracab

HERE = Path(__file__).resolve().parent
# trackviz.avatar's release and hash, copied: importing it would import torch and MHR
MHR_RELEASE = "https://github.com/facebookresearch/MHR/releases/download/v1.0.1/assets.zip"
MHR_SHA256 = "e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94"
STEP = 0.002          # metres per int16 step: +-65 m covers the pitch and its surround
MISSING = -32768
PATTERNS = ("solid", "halves", "stripes", "hoops")

# The kits a --kits file overrides field by field. A shirt is a pattern over its colours (halves:
# the wearer's left half the first colour; stripes and hoops alternate them), with sleeves of
# their own colour or, when null, the pattern's. `print` is the number and name on the back.
KITS = {
    "home": {"shirt": {"pattern": "solid", "colours": ["#c8102e"], "sleeves": None},
             "shorts": "#ffffff", "socks": "#c8102e", "boots": "#1b1b1b", "print": "#ffffff",
             "keeper": {"shirt": {"pattern": "solid", "colours": ["#2bb673"], "sleeves": None},
                        "shorts": "#1f7a4d", "socks": "#2bb673", "boots": "#1b1b1b",
                        "print": "#0d2b1c", "gloves": "#f4f4f4"}},
    "away": {"shirt": {"pattern": "solid", "colours": ["#1e4fd8"], "sleeves": None},
             "shorts": "#14245c", "socks": "#1e4fd8", "boots": "#f2f2f2", "print": "#ffffff",
             "keeper": {"shirt": {"pattern": "solid", "colours": ["#f6d80f"], "sleeves": None},
                        "shorts": "#1b1b1b", "socks": "#f6d80f", "boots": "#1b1b1b",
                        "print": "#1b1b1b", "gloves": "#ff6a13"}},
    "officials": {"shirt": {"pattern": "solid", "colours": ["#2a2a2a"], "sleeves": None},
                  "shorts": "#1b1b1b", "socks": "#1b1b1b", "boots": "#1b1b1b",
                  "print": "#d9d9d9"},
    # one tone for everyone unless a player's own is given: the data says nothing about skin
    "skin": "#c99a7d",
    # each team's keeper by jersey; left out, the player furthest up the pitch over the window
    "keepers": {},
    # per player, by side and jersey: {"home": {"4": {"skin": "#8d5a3b"}}}
    "players": {},
}


def merged(base: dict, over: dict) -> dict:
    """`base` with every field `over` gives replaced, nested dicts merged; keys starting with _
    (notes) ignored."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k.startswith("_"):
            continue
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k),
                                                                            dict) else v
    return out


def check_kits(kits: dict) -> None:
    """Every shirt's pattern known and its colours given."""
    for side in ("home", "away", "officials"):
        shirts = [kits[side]["shirt"]] + ([kits[side]["keeper"]["shirt"]]
                                          if "keeper" in kits[side] else [])
        for shirt in shirts:
            if shirt["pattern"] not in PATTERNS:
                raise SystemExit(f"{side}: shirt pattern {shirt['pattern']!r} is not one of "
                                 f"{', '.join(PATTERNS)}")
            if not shirt["colours"]:
                raise SystemExit(f"{side}: a shirt needs at least one colour")


def mhr_archive() -> Path:
    """MHR's release archive in trackviz's cache, downloaded the first time and checked."""
    folder = Path(os.environ.get("TRACKVIZ_MHR",
                                 Path.home() / ".cache" / "trackviz" / "mhr-1.0.1"))
    archive = folder / "assets.zip"
    if not archive.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".part")
        print(f"downloading MHR's assets (199 MB) to {folder}", file=sys.stderr)
        urllib.request.urlretrieve(MHR_RELEASE, part)
        part.rename(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != MHR_SHA256:
        raise ValueError(f"{archive} is not MHR v1.0.1's release archive")
    return archive


def mhr_mesh(lod: int) -> tuple[bytes, str]:
    """lod{lod}.fbx and MHR's licence text, out of the release archive."""
    with zipfile.ZipFile(mhr_archive()) as z:
        return (z.read(f"assets/lod{lod}.fbx"),
                z.read("assets/LICENSE.txt").decode("utf-8", "replace"))


def pitch(meta: dict, info: tracab.MatchInfo | None) -> tuple[float, float]:
    """The pitch's length and width in metres: the metadata file's, else the skeleton file's
    tracking area less its padding, else 105 x 68."""
    if info is not None and info.pitch and 90 <= info.pitch[0] <= 125:
        return info.pitch
    try:
        length = (meta["pitch_long"] - meta["pitch_padding_left"]
                  - meta["pitch_padding_right"]) / 10
        width = (meta["pitch_short"] - meta["pitch_padding_top"]
                 - meta["pitch_padding_bottom"]) / 10
    except (KeyError, TypeError):
        return 105.0, 68.0
    return (length, width) if 90 <= length <= 125 and 45 <= width <= 90 else (105.0, 68.0)


def keepers(s: tracab.Skeletons, kits: dict) -> dict[int, int]:
    """Each team's keeper's jersey: the kits file's, else the player whose pelvis sits furthest
    from the halfway line over the window, by median."""
    out = {}
    pelvis = s.points[:, :, tracab.PART_NAMES.index("pelvis"), 0]
    for team, side in ((1, "home"), (0, "away")):
        given = kits["keepers"].get(side)
        if given is not None:
            out[team] = int(given)
            continue
        mine = np.flatnonzero(s.team == team)
        if len(mine):
            depth = [np.nanmedian(np.abs(pelvis[:, k])) if np.isfinite(pelvis[:, k]).any()
                     else -1 for k in mine]
            out[team] = int(s.jersey[mine[int(np.argmax(depth))]])
    return out


def people(s: tracab.Skeletons, info: tracab.MatchInfo | None, kits: dict) -> list[dict]:
    """Each person's jersey, name, role and resolved kit, as the page draws them."""
    keeper = keepers(s, kits)
    out = []
    for team, jersey in zip(s.team.tolist(), s.jersey.tolist()):
        side = tracab.TEAMS[team]
        role = ("official" if team == 3 else "keeper" if keeper.get(team) == jersey
                else "player")
        kit = kits[side]
        if role == "keeper":
            kit = {**{k: v for k, v in kit.items() if k != "keeper"}, **kit["keeper"]}
        kit = {k: v for k, v in kit.items() if k != "keeper"}
        own = kits["players"].get(side, {}).get(str(jersey), {})
        name = info.name(team, jersey) if info is not None and team != 3 else None
        if team == 3:
            name = {0: "Referee", 1: "Assistant", 2: "Assistant"}.get(jersey, "Official")
        out.append({"team": team, "jersey": jersey, "role": role, "name": name,
                    "kit": {**kit, "gloves": kit.get("gloves")},
                    "skin": own.get("skin", kits["skin"])})
    return out


def pack(s: tracab.Skeletons, meta: dict, info: tracab.MatchInfo | None, fps: int,
         kits: dict) -> bytes:
    """The window as the page reads it: a JSON header's length (uint32), the header, then the
    points (F, P, 21, 3) and the ball (F, 3) as little-endian int16 in STEP metres."""
    def q(a: np.ndarray) -> np.ndarray:
        out = np.round(a / STEP)
        out = np.where(np.isfinite(out), np.clip(out, -32767, 32767), MISSING)
        return out.astype("<i2")
    length, width = pitch(meta, info)
    teams = {"1": "Home", "0": "Away"}
    if info is not None:
        teams.update({str(k): v for k, v in info.teams.items()})
    head = {"fps": fps, "frame0": int(s.frame[0]), "frames": len(s.frame), "step": STEP,
            "missing": MISSING, "parts": list(tracab.PART_NAMES),
            "people": people(s, info, kits), "teams": teams,
            "periods": {str(k): v for k, v in (info.periods if info else {}).items()},
            "pitch": {"length": length, "width": width},
            "gaps": int(np.sum(np.diff(s.frame) != 1))}
    blob = json.dumps(head).encode()
    return gzip.compress(struct.pack("<I", len(blob)) + blob + q(s.points).tobytes()
                         + q(s.ball).tobytes(), 6)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("parquet", type=Path, help="a TRACAB TF15 skeleton file")
    p.add_argument("--start", type=int, help="first TRACAB frame (default: the first half's, "
                   "else the file's first frame)")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--fps", type=int, help="the frame rate, when neither file gives it "
                   "(TRACAB delivers 25, 30, 50 or 60)")
    p.add_argument("--meta", type=Path, help="the match's metadata file (default: the one next "
                   "to the skeletons)")
    p.add_argument("--kits", type=Path, help="a JSON file of kits (kits.example.json)")
    p.add_argument("--lod", type=int, default=3, choices=range(0, 7),
                   help="MHR's level of detail: 1 is finer and slower to load, 3 the default")
    p.add_argument("--out", type=Path, default=HERE / "tracab3d.html")
    args = p.parse_args()

    meta = tracab.metadata(args.parquet)
    meta_path = args.meta or tracab.find_match_info(args.parquet)
    info = tracab.read_match_info(meta_path) if meta_path else None
    print(f"match metadata: {meta_path or 'none found'}", file=sys.stderr)
    kits = merged(KITS, json.loads(args.kits.read_text(encoding="utf-8"))) if args.kits else KITS
    check_kits(kits)

    fps = args.fps or (info.fps if info else None) or meta.get("framerate")
    if not isinstance(fps, int):
        raise SystemExit("no frame rate in the metadata: give it with --fps")
    start = args.start
    if start is None:
        start = (info.periods.get(1, (None,))[0] if info else None) or meta.get("phase_1_start")
    if not isinstance(start, int):
        start = int(pq.read_table(args.parquet, columns=["frame_number"])["frame_number"]
                    .to_numpy().min())
        print(f"no first half's start in the metadata: starting at the file's first frame, "
              f"{start}", file=sys.stderr)
    last = start + round(args.seconds * fps) - 1
    skeletons = tracab.read_skeletons(args.parquet, start, last)
    if len(skeletons.frame) == 0:
        raise SystemExit(f"no frames between {start} and {last}")
    data = pack(skeletons, meta, info, fps, kits)
    fbx, licence = mhr_mesh(args.lod)

    page = (HERE / "page.html").read_text(encoding="utf-8")
    title = (f"{info.teams.get(1, 'Home')} – {info.teams.get(0, 'Away')}" if info and info.teams
             else args.parquet.stem)
    for key, value in {"/*TITLE*/": json.dumps(title), "/*DATA*/": json.dumps(
            base64.b64encode(data).decode()), "/*MESH*/": json.dumps(
            base64.b64encode(fbx).decode()), "/*LICENCE*/": json.dumps(licence)}.items():
        if key not in page:
            raise ValueError(f"page.html has no {key}")
        page = page.replace(key, value, 1)
    args.out.write_text(page, encoding="utf-8")
    print(f"{args.out}: {len(skeletons.frame)} frames at {fps} Hz, {len(skeletons.team)} people, "
          f"{args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
