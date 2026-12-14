"""Formula 13 of Wide Open Gazes against its own Figure 2: which angular coefficient drew it.

Appendix B.1 prints c_a = min(0.3 v + 0.2, 0.5); the reference code uses 0.03 v + 0.2. With 0.3 the
coefficient saturates at 1 m/s, so panels 2b-2d (1, 3 and 9 m/s) would share one angular profile;
with 0.03 it is 0.23, 0.29 and 0.47. The panels come from the reference notebook, drawn by its
`plot_matrix`: the field of view, normalised to its peak, through `hot_r` at alpha 0.5 over a white
pitch. This reads each panel back into values by the nearest colour of that blend, leaving out
pixels far from it (pitch lines), and fits

    ln V = k - c_r (d / 75)^2 - c_a (theta / 0.4)^2

on a polar grid around the player. c_r is Formula 14 in both versions, so it checks the reading.
The same values are then compared with trackviz.vision's field of view at those points.

Run with PyMuPDF, the package installed and the paper's PDF (arXiv:2602.18519v1):
    python docs/research/checks/vision_figure2.py /path/to/2602.18519v1.pdf
"""
import sys

import numpy as np
import pymupdf
from matplotlib import colormaps

from trackviz.vision import Vision

# Figure 2 sits on the sixth page; panels b, c and d draw 1, 3 and 9 m/s, and the player and head
# angle are those of the reference's vision-basic.ipynb.
PAGE = 5
SPEEDS = (1.0, 3.0, 9.0)
PLAYER, HEAD_RAD = (22.0, 34.0), 0.538
PITCH = (105.0, 68.0)
SIGMA_R_M, SIGMA_A_RAD = 75.0, 0.4
OFF_BLEND = 0.02                           # RGB; a pixel farther from the blend is a line

BLEND_V = np.linspace(0.0, 1.0, 2001)
BLEND = 0.5 * colormaps["hot_r"](BLEND_V)[:, :3] + 0.5


def panels(pdf: str) -> list[np.ndarray]:
    """The four panels of Figure 2 as RGB arrays in [0, 1], in reading order a, b, c, d."""
    doc = pymupdf.open(pdf)
    page = doc[PAGE]
    found = []
    for xref, *_ in page.get_images(full=True):
        pix = pymupdf.Pixmap(doc, xref)
        # Figure 2's panels are the images on the page wider than 900 px
        if pix.width > 900:
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
            found.append((page.get_image_rects(xref)[0], rgb[..., :3] / 255.0))
    mid = np.mean([rect.y0 for rect, _ in found])
    return [img for _, img in sorted(found, key=lambda f: (f[0].y0 > mid, f[0].x0))]


def pitch_box(img: np.ndarray) -> tuple[float, float, float, float]:
    """Pixel centres of the left, right, top and bottom touchlines: the outermost long grey runs."""
    grey = (np.ptp(img, axis=2) < 0.03) & (img.mean(axis=2) > 0.55) & (img.mean(axis=2) < 0.85)
    cols = np.flatnonzero(grey.sum(axis=0) > 0.3 * img.shape[0])
    rows = np.flatnonzero(grey.sum(axis=1) > 0.3 * img.shape[1])

    def centre(run):
        return float(np.mean(run))
    return (centre(cols[cols < cols[0] + 5]), centre(cols[cols > cols[-1] - 5]),
            centre(rows[rows < rows[0] + 5]), centre(rows[rows > rows[-1] - 5]))


def read(img: np.ndarray) -> tuple[np.ndarray, ...]:
    """Distance, angle off the head, pitch x and y, and value of every pixel of the polar grid
    whose colour lies on the blend."""
    left, right, top, bottom = pitch_box(img)
    d, theta = np.meshgrid(np.arange(8.0, 32.5, 0.5), np.deg2rad(np.arange(-50.0, 51.0, 1.0)))
    d, theta = d.ravel(), theta.ravel()
    x = PLAYER[0] + d * np.cos(HEAD_RAD + theta)
    y = PLAYER[1] + d * np.sin(HEAD_RAD + theta)
    px = np.rint(left + x / PITCH[0] * (right - left)).astype(int)
    py = np.rint(bottom - y / PITCH[1] * (bottom - top)).astype(int)
    gap = np.linalg.norm(img[py, px][:, None, :] - BLEND[None], axis=2)
    nearest = gap.argmin(axis=1)
    keep = (gap[np.arange(len(d)), nearest] < OFF_BLEND) & (BLEND_V[nearest] > 0)
    return d[keep], theta[keep], x[keep], y[keep], BLEND_V[nearest[keep]]


def main() -> None:
    _, *figure = panels(sys.argv[1])
    print("| panel | v m/s | c_r read | c_r Formula 14 | c_a read | c_a code, 0.03 | "
          "c_a Formula 13, 0.3 | trackviz, median and p99 of abs(V - read) | pixels |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, v, img in zip("bcd", SPEEDS, figure):
        d, theta, x, y, value = read(img)
        design = np.column_stack([np.ones(len(d)), -(d / SIGMA_R_M) ** 2,
                                  -(theta / SIGMA_A_RAD) ** 2])
        (_, c_r, c_a), *_ = np.linalg.lstsq(design, np.log(value), rcond=None)
        ours = Vision(x=PLAYER[0] - PITCH[0] / 2, y=PLAYER[1] - PITCH[1] / 2,
                      head_angle=HEAD_RAD, speed=v, pitch=PITCH)
        off = np.abs(ours.sample(ours.field_of_view(), x - PITCH[0] / 2, y - PITCH[1] / 2) - value)
        print(f"| 2{name} | {v:.0f} | {c_r:.3f} | {min(0.25 * v + 0.1, 2.6):.3f} | {c_a:.3f} | "
              f"{min(0.03 * v + 0.2, 0.5):.3f} | {min(0.3 * v + 0.2, 0.5):.3f} | "
              f"{np.median(off):.3f}, {np.percentile(off, 99):.3f} | {len(d):,} |")


if __name__ == "__main__":
    main()
