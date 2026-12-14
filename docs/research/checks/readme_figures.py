"""The README's two figures from one command, drawn on the open data's A-League matches alone.

The before and the after: one player's view at one frame, Bekkers' model of his field of view and
of what the others hide, drawn by the 70-line plot.py that ships with the model's reference
implementation, and by trackviz. The reference is fetched once at its pinned commit into a cache
outside git, checked against that commit, and imported from there under a name of its own. It is
fed the frame in its own frame of reference, metres from the pitch's corner, at its own defaults,
one cell per metre and its 1.8 m torso, and its `plot` draws it untouched, so the before shows the
model and its drawing as they ship; the head, the shoulders and the speed are the ones the
package reads (`trackviz.player_view.inputs`). The after is the package's standard figure of the
same player, whose departures from the reference `trackviz.vision` declares. The before sits over
the after at one width, so each takes the README's whole column.

The measured and the estimated: one frame of a match with body pose where the pose measures the
head of the player on the ball, or the one nearest it, and does not see another's, the unseen
player nearest the ball, whose head is estimated from his run: the first player's view at full
strength, the second's cone alone, muted and dashed, as the package tells the two apart.

    python docs/research/checks/readme_figures.py --out docs/figures
"""
import argparse
import importlib
import subprocess
import sys
import types
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import PIL.Image  # noqa: E402

from trackviz import layers, player_view, style  # noqa: E402
from trackviz.scene import Scene  # noqa: E402
from trackviz.viz import Theme, canvas  # noqa: E402

REPO = "https://github.com/USSoccerFederation/ssac26_visual_exploratory_behavior"
COMMIT = "9c4b37c7d41af057dc630cec875da7e3ac672129"
MATCH, VIEW_FRAME, PAIR_FRAME = 1996435, 28184, 28175
PAIR_TITLE = "One head measured from the pose and one estimated from the run"
GAP_IN = 0.3            # between the before and the after, set by eye


def fetch(cache: Path) -> Path:
    """The reference repository at COMMIT in `cache`, fetched the first time, and checked to be
    that commit with nothing changed in it."""
    folder = cache / f"ssac26-{COMMIT[:7]}"
    git = ["git", "-C", str(folder)]
    if not (folder / ".git").exists():
        folder.mkdir(parents=True, exist_ok=True)
        for args in (["init", "-q"], ["remote", "add", "origin", REPO],
                     ["fetch", "-q", "--depth", "1", "origin", COMMIT],
                     ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(git + args, check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    changed = subprocess.run(git + ["status", "--porcelain"], check=True, capture_output=True,
                             text=True).stdout.strip()
    if head != COMMIT or changed:
        raise RuntimeError(f"{folder} is not {COMMIT} as fetched: delete it and run again")
    return folder


def reference(folder: Path) -> type:
    """The reference's `Vision`, its `src` folder imported as a package called ssac26, so the
    generic name meets no other."""
    package = types.ModuleType("ssac26")
    package.__path__ = [str(folder / "src")]
    sys.modules["ssac26"] = package
    return importlib.import_module("ssac26.vision").Vision


def before(scene: Scene, frame: int, me: int, vision_class: type, dpi: int, path: Path) -> Path:
    """The reference's own figure of `me`'s view at `frame`, as its `plot` draws it."""
    ctx = scene.at(frame)
    p = ctx.players
    ids = p["player_id"].to_numpy()
    head, _, speed, facing = player_view.inputs(ctx, me)
    length, width = ctx.match.pitch_length, ctx.match.pitch_width
    # metres from the pitch's corner, the reference's frame
    xy = p[["x", "y"]].to_numpy(float) + (length / 2, width / 2)
    mine, others = ids == me, ids != me
    ref = vision_class(x=float(xy[mine, 0][0]), y=float(xy[mine, 1][0]), head_angle=head,
                       speed=speed, pitch_length=length, pitch_width=width)
    with warnings.catch_warnings():
        # its plot ends in plt.show(), which the file backend declines
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
        ref.plot("vision", x2s=list(xy[others, 0]), y2s=list(xy[others, 1]),
                 a2s=list(facing[others]))
    fig = plt.gcf()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def stacked(paths: list[Path], out: Path, background: str, dpi: int) -> Path:
    """The images of `paths` at one width, top to bottom, GAP_IN apart on `background`."""
    images = [PIL.Image.open(p).convert("RGB") for p in paths]
    wide = max(im.width for im in images)
    images = [im.resize((wide, round(im.height * wide / im.width)), PIL.Image.LANCZOS)
              for im in images]
    gap = round(GAP_IN * dpi)
    sheet = PIL.Image.new("RGB", (wide, sum(im.height for im in images) + gap * (len(images) - 1)),
                          tuple(round(255 * c) for c in style.srgb([background])[0]))
    y = 0
    for im in images:
        sheet.paste(im, (0, y))
        y += im.height + gap
    sheet.save(out)
    return out


def pair(scene: Scene, frame: int) -> tuple[int, int]:
    """The player whose head the pose measures, the one on the ball or the one nearest it, and
    the player nearest the ball whom the pose does not see."""
    ctx = scene.at(frame)
    me = player_view.observer(ctx, None)
    heads = player_view.from_pose(ctx, "head_angle")
    if me is None or not np.isfinite(heads[me]):
        raise ValueError(f"at {frame} the pose does not measure the head of the player on the "
                         "ball: pick another frame")
    p = ctx.players.set_index("player_id")
    unseen = [pid for pid in p.index if pid != me and not np.isfinite(heads[pid])]
    if not unseen:
        raise ValueError(f"at {frame} the pose sees every player: pick another frame")
    ball = ctx.frame[["ball_x", "ball_y"]].to_numpy(float)
    near = np.hypot(p.loc[unseen, "x"] - ball[0], p.loc[unseen, "y"] - ball[1])
    return me, int(near.idxmin())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="a folder for the two figures")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "trackviz",
                    help="where the reference implementation is fetched to")
    ap.add_argument("--match", type=int, default=MATCH, help="a match with body pose")
    ap.add_argument("--view-frame", type=int, default=VIEW_FRAME)
    ap.add_argument("--pair-frame", type=int, default=PAIR_FRAME)
    ap.add_argument("--preset", default="skillcorner", choices=list(style.PRESETS))
    ap.add_argument("--mode", default="light", choices=("dark", "light"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theme = Theme.preset(args.preset, args.mode)
    scene = Scene.load(args.match)

    me = player_view.observer(scene.at(args.view_frame), None)
    # the two halves of the first figure stay in the cache, out of git, beside the reference
    old = before(scene, args.view_frame, me, reference(fetch(args.cache)), theme.dpi,
                 args.cache / "vision-before.png")
    c = canvas.figure(scene, args.view_frame, [layers.get("vision", player=me)], theme=theme)
    new = c.save(args.cache / "vision-after.png")
    plt.close(c.fig)
    print(stacked([old, new], args.out / "vision-before-after.png", theme.palette.stage,
                  theme.dpi))

    seen, unseen = pair(scene, args.pair_frame)
    c = canvas.figure(scene, args.pair_frame,
                      [layers.get("vision", player=seen),
                       layers.get("vision", player=unseen, field=False, ring=False)],
                      title=PAIR_TITLE, theme=theme)
    print(c.save(args.out / "vision-measured-estimated.png"))
    plt.close(c.fig)


if __name__ == "__main__":
    main()
