"""The 2D tour: every registered layer of one frame as a video, a few seconds each under three
settings that change on screen, for a reader to close each layer or correct it; a map covers a
span, is one picture and draws in no video (`trackviz.maps`), so the design audit's figures show
the maps.

Each layer plays on a stretch of 1996435 where it has something to show, the frames its tests and
the design audit read, as it ships first and then with one of its own keywords and one of the
figure's or the theme's changed: an element off or on, the light mode, the skillcorner preset, a
club's colours, the turf, a window, the provider's grid or whom it is drawn for. Every clip is
`trackviz.viz.video.passage`'s, the package's standard figure frame by frame, and every setting
replays the same STEP steps of tracking centred on the layer's frame, so only the setting changes
between them. The frames are set centred in a WIDTH by HEIGHT picture on their own stage, a band
under it names the layer and what changed, and the whole is written as one mp4 through ffmpeg,
with `index.txt` beside it saying where each setting starts.

    python docs/research/checks/tour.py --out DIR [--only LAYER ...] [--jobs N]
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trackviz import layers, style
from trackviz.scene import Scene
from trackviz.viz import video
from trackviz.viz.theme import Theme

# no window toolkit: with a display, matplotlib's default Tk crashes once the drawing processes'
# threads collect its figures
matplotlib.use("Agg")
MATCH = 1996435
STEP = 25                       # steps of tracking a setting holds, 2.5 s over STEP + 1 frames
WIDTH, HEIGHT, BAND = 1920, 1080, 120
# a club's colours in place of the preset's, one per meaning, chosen to pass `style.check`
CLUB = {"safe": "#00d18f", "danger": "#ff5a36", "focus": "#8f6bff"}
LIGHT, SKILLCORNER = {"mode": "light"}, {"name": "skillcorner"}
SHIPS = ("As it ships", {}, {}, {})
# each layer: the frame its middle setting centres on, and its settings, each the words on screen,
# the layer's keywords, the figure's (`canvas.figure`) and the theme's (`Theme.preset`)
TOUR = {
    "movement": (28183, [SHIPS, ("trail_s=1.5, arrows=False", {"trail_s": 1.5, "arrows": False},
                                 {}, {}),
                         ("ahead_s=2, light mode", {"ahead_s": 2.0}, {}, LIGHT)]),
    "pitch_control": (28183, [SHIPS, ("light mode", {}, {}, LIGHT),
                              ("window='right', a half upright", {}, {"window": "right"}, {})]),
    "dominant_regions": (28183, [SHIPS, ("who='home'", {}, {"who": "home"}, {}),
                                 ("skillcorner preset", {}, {}, SKILLCORNER)]),
    "offside": (28183, [SHIPS, ("tags=True", {"tags": True}, {}, {}),
                        ("turf=True, light mode", {}, {"turf": True}, LIGHT)]),
    "possession": (25192, [SHIPS, ("epv=(), no EPV columns", {"epv": ()}, {}, {}),
                           ("light mode", {}, {}, LIGHT)]),
    "block": (25192, [SHIPS, ("extents=False", {"extents": False}, {}, {}),
                      ("keeper=False, turf=True", {"keeper": False}, {"turf": True}, {})]),
    "last_line": (25192, [SHIPS, ("height=False", {"height": False}, {}, {}),
                          ("source='provider'", {"source": "provider"}, {}, {})]),
    "defensive_lines": (25240, [SHIPS, ("lines=('last',)", {"lines": ("last",)}, {}, {}),
                                ("light mode", {}, {}, LIGHT)]),
    "pass_lines": (790, [SHIPS, ("words=False", {"words": False}, {}, {}),
                         ("skillcorner preset, light mode", {}, {}, SKILLCORNER | LIGHT)]),
    "passing_options": (28163, [SHIPS, ("edges=False, xc=False", {"edges": False, "xc": False},
                                        {}, {}),
                                ("moment=True, a club's colours", {"moment": True}, {}, CLUB)]),
    "accessible_space": (28183, [SHIPS, ("dangerous=True", {"dangerous": True}, {}, {}),
                                 ("turf=True", {}, {"turf": True}, {})]),
    "cover_shadow": (28183, [SHIPS, ("dangerous=False", {"dangerous": False}, {}, {}),
                             ("light mode", {}, {}, LIGHT)]),
    "obso": (28183, [SHIPS, ("light mode", {}, {}, LIGHT), ("turf=True", {}, {"turf": True}, {})]),
    # round 28183 a frame marks 14 pairs, more than a column lists; 28142's stretch marks 12 at most
    "marking": (28142, [SHIPS, ("tags=True, words on the pitch", {}, {"tags": True}, {}),
                        ("light mode", {}, {}, LIGHT)]),
    "pressing_intensity": (28183, [SHIPS, ("targets='carrier'", {"targets": "carrier"}, {}, {}),
                                   ("total=False, light mode", {"total": False}, {}, LIGHT)]),
    "vision": (28184, [SHIPS, ("shade='danger'", {"shade": "danger"}, {}, {}),
                       ("light mode", {}, {}, LIGHT)]),
    "options_in_view": (28168, [SHIPS, ("occlusion=False", {"occlusion": False}, {}, {}),
                                ("light mode", {}, {}, LIGHT)]),
    "runs": (28168, [SHIPS, ("moment=True, full on its passing moment", {"moment": True}, {}, {}),
                     ("skillcorner preset", {}, {}, SKILLCORNER)]),
    "engagements": (612, [SHIPS, ("trails=False", {"trails": False}, {}, {}),
                          ("chain=False, light mode", {"chain": False}, {}, LIGHT)]),
    "phases": (25192, [SHIPS, ("grid=True, the provider's channels and thirds", {},
                               {"grid": True}, {}),
                       ("turf=True, light mode", {}, {"turf": True}, LIGHT)]),
    "formations": (28162, [SHIPS, ("team='with', the team on the ball", {"team": "with"}, {}, {}),
                           ("light mode", {}, {}, LIGHT)]),
    "arrival_pressure": (28162, [SHIPS, ("light mode", {}, {}, LIGHT),
                                 ("skillcorner preset", {}, {}, SKILLCORNER)]),
}


def layer(scene: Scene, name: str, centre: int, own: dict) -> layers.Layer:
    """The layer with its keywords: OBSO on the package's location xG, as the 3D page gives it one,
    and the vision from the player it starts from, so the clip keeps one observer."""
    if name == "obso":
        from trackviz.annealing import package_xg
        own = {"xg": package_xg(), "xg_name": "trackviz's location xG"} | own
    if name == "vision":
        from trackviz.player_view import observer
        own = {"player": observer(scene.at(centre), None)} | own
    return layers.get(name, **own)


def span(scene: Scene, centre: int) -> tuple[int, int]:
    """The first and the last tracked frame STEP steps apart centred on `centre`, in its half."""
    f = scene.frames
    half = np.sort(f.index[f["period"] == f.loc[centre, "period"]].to_numpy())
    at = np.searchsorted(half, centre) - STEP // 2
    if at < 0 or at + STEP >= len(half):
        raise ValueError(f"{STEP} frames round {centre} leave its half")
    return int(half[at]), int(half[at + STEP])


def band(top: str, below: str) -> np.ndarray:
    """(BAND, WIDTH, 3) the band under a picture: the layer in the label's weight, what changed
    under it, on the dark stage."""
    paths = dict(zip(style.FONT_FILES, style.font_paths()))
    big = ImageFont.truetype(paths["Inter-SemiBold"], 40)
    small = ImageFont.truetype(paths["Inter-Regular"], 30)
    img = Image.new("RGB", (WIDTH, BAND), style.GREYS[950])
    draw = ImageDraw.Draw(img)
    draw.text((40, 18), top, font=big, fill=style.GREYS[25])
    draw.text((40, 70), below, font=small, fill=style.GREYS[300])
    return np.asarray(img)


def framed(px: np.ndarray, under: np.ndarray) -> np.ndarray:
    """A video frame centred on its own stage in the WIDTH by HEIGHT picture, the band under it."""
    rgb = px[..., :3]
    h, w = rgb.shape[:2]
    if h > HEIGHT or w > WIDTH:
        raise ValueError(f"a frame of {w} by {h} does not fit the tour's {WIDTH} by {HEIGHT}")
    out = np.empty((HEIGHT + BAND, WIDTH, 3), np.uint8)
    out[:HEIGHT] = rgb[0, 0]
    y, x = (HEIGHT - h) // 2, (WIDTH - w) // 2
    out[y:y + h, x:x + w] = rgb
    out[HEIGHT:] = under
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--out", type=Path, required=True, help="a folder git ignores")
    a.add_argument("--only", nargs="+", choices=list(TOUR), help="some layers, in the tour's order")
    a.add_argument("--jobs", type=int, default=-1)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scene = Scene.load(MATCH)
    names = [n for n in TOUR if not args.only or n in args.only]
    path = args.out / "tour.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           f"{WIDTH}x{HEIGHT + BAND}", "-r", str(video.FPS_OUT), "-i", "-", "-c:v", video.CODEC,
           "-crf", str(video.CRF), "-pix_fmt", video.PIXELS, "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    index, written = [], 0
    try:
        for i, name in enumerate(names, 1):
            centre, settings = TOUR[name]
            first, last = span(scene, centre)
            for k, (words, own, figure, look) in enumerate(settings, 1):
                theme = Theme.preset(**look)
                clip = video.passage(scene, first, last, [layer(scene, name, centre, own)],
                                     theme=theme, **figure)
                title = str(clip.figure["title"])
                under = band(f"{i}/{len(names)}  {title}   ·   {name}",
                             f"{k}/{len(settings)}  {words}")
                index.append(f"{written / video.FPS_OUT:6.1f} s  {i}/{len(names)} {name} "
                             f"{k}/{len(settings)}  {words}  (frames {first}-{last})")
                print(index[-1], flush=True)
                for px in video.frames(clip, args.jobs):
                    proc.stdin.write(framed(px, under).tobytes())
                    written += 1
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg exited with {proc.returncode}")
    except BaseException:
        proc.kill()
        proc.communicate()
        path.unlink(missing_ok=True)
        raise
    (args.out / "index.txt").write_text("\n".join(index) + f"\n{written / video.FPS_OUT:6.1f} s "
                                        f"in all, {written} frames\n")
    print(f"{path}: {written} frames, {written / video.FPS_OUT:.1f} s")


if __name__ == "__main__":
    main()
