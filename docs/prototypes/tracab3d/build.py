"""A TRACAB skeletal minute as one 3D page: MHR's body posed straight from the 21 points in the
browser, with no fitting, so the page plays a whole match as fast as it plays a minute.

    python docs/prototypes/tracab3d/build.py MATCH.parquet                  # the first minute
    python docs/prototypes/tracab3d/build.py MATCH.parquet --start 1312000 --seconds 30

The page, tracab3d.html by default, is written next to this script and stays out of git: it
carries the provider's data. It inlines the window's points (int16, 2 mm steps, gzipped) and MHR's
mesh at LOD 3 (lodN.fbx from MHR's release, Apache-2.0), which three.js's FBXLoader reads. The
release archive is the one trackviz.avatar uses, in the same cache; it is downloaded once (199 MB)
and checked against its hash. Nothing here needs torch or pymomentum, so it runs on any machine.
"""
import argparse
import base64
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


def mhr_mesh(lod: int) -> tuple[bytes, str]:
    """lod{lod}.fbx and MHR's licence text, out of the release archive in trackviz's cache."""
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
    with zipfile.ZipFile(archive) as z:
        return (z.read(f"assets/lod{lod}.fbx"),
                z.read("assets/LICENSE.txt").decode("utf-8", "replace"))


def pitch(meta: dict) -> tuple[float, float]:
    """The pitch's length and width in metres: the tracking area less its padding, else 105 x 68."""
    try:
        length = (meta["pitch_long"] - meta["pitch_padding_left"]
                  - meta["pitch_padding_right"]) / 10
        width = (meta["pitch_short"] - meta["pitch_padding_top"]
                 - meta["pitch_padding_bottom"]) / 10
    except (KeyError, TypeError):
        return 105.0, 68.0
    return (length, width) if 90 <= length <= 125 and 45 <= width <= 90 else (105.0, 68.0)


def pack(s: tracab.Skeletons, meta: dict, fps: int) -> bytes:
    """The window as the page reads it: a JSON header's length (uint32), the header, then the
    points (F, P, 21, 3) and the ball (F, 3) as little-endian int16 in STEP metres."""
    def q(a):
        out = np.round(a / STEP)
        out = np.where(np.isfinite(out), np.clip(out, -32767, 32767), MISSING)
        return out.astype("<i2")
    length, width = pitch(meta)
    head = {"fps": fps, "frame0": int(s.frame[0]), "frames": len(s.frame), "step": STEP,
            "missing": MISSING, "parts": list(tracab.PART_NAMES),
            "people": [{"team": int(t), "jersey": int(j)} for t, j in zip(s.team, s.jersey)],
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
    p.add_argument("--fps", type=int, help="the frame rate, for a file whose metadata has none "
                   "(TRACAB delivers 25, 30, 50 or 60)")
    p.add_argument("--lod", type=int, default=3, choices=range(0, 7),
                   help="MHR's level of detail: 1 is finer and slower to load, 3 the default")
    p.add_argument("--out", type=Path, default=HERE / "tracab3d.html")
    args = p.parse_args()

    meta = tracab.metadata(args.parquet)
    fps = args.fps or meta.get("framerate")
    if not isinstance(fps, int):
        raise SystemExit("the file's metadata has no framerate: give it with --fps")
    start = args.start if args.start is not None else meta.get("phase_1_start")
    if not isinstance(start, int):
        start = int(pq.read_table(args.parquet, columns=["frame_number"])["frame_number"]
                    .to_numpy().min())
        print(f"no phase_1_start in the file's metadata: starting at its first frame, {start}",
              file=sys.stderr)
    last = start + round(args.seconds * fps) - 1
    skeletons = tracab.read_skeletons(args.parquet, start, last)
    if len(skeletons.frame) == 0:
        raise SystemExit(f"no frames between {start} and {last}")
    data = pack(skeletons, meta, fps)
    fbx, licence = mhr_mesh(args.lod)

    page = (HERE / "page.html").read_text(encoding="utf-8")
    title = f"{args.parquet.stem} · frames {skeletons.frame[0]}–{skeletons.frame[-1]}"
    for key, value in {"/*TITLE*/": json.dumps(title), "/*DATA*/": json.dumps(
            base64.b64encode(data).decode()), "/*MESH*/": json.dumps(
            base64.b64encode(fbx).decode()), "/*LICENCE*/": json.dumps(licence)}.items():
        if key not in page:
            raise ValueError(f"page.html has no {key}")
        page = page.replace(key, value, 1)
    args.out.write_text(page, encoding="utf-8")
    people = len(skeletons.team)
    print(f"{args.out}: {len(skeletons.frame)} frames at {fps} Hz, {people} people, "
          f"{args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
