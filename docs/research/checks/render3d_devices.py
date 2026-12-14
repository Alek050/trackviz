"""The clip built on one device against the clip built on another: whether a CPU gives the GPU's
bodies, read as render3d_devices.prereg.md fixes it.

`build` builds the clip's window as trackviz.viewer.data builds it, on the device asked for,
and keeps what is compared: every vertex of every body as drawn and of its boots, the
ball as drawn, each touch, and Law 11's reading on every pose frame. `compare` sets two kept
builds side by side and prints each measure of the sheet with its tolerance and PASS or FAIL. A
build runs with the machine free and under a memory cap.

    python docs/research/checks/render3d_devices.py build --device cpu OUT.npz
    python docs/research/checks/render3d_devices.py compare GPU.npz CPU.npz
"""
import argparse
import base64
import pathlib
import resource
import sys
import time

import numpy as np
import torch

VIEWER = pathlib.Path(__file__).resolve().parents[2] / "prototypes" / "viewer3d"
# The tolerance render3d_devices.prereg.md fixes, at the 99th percentile and at most: what the
# page's own rounding of the pose correctives moved a vertex on the clip the sheet read.
P99_MM, MAX_MM = 1.60, 14.8


def build(device: str | None, out: str) -> None:
    """The clip's window on `device`, kept in `out`."""
    sys.path.insert(0, str(VIEWER))
    from extract_pose import CLIP
    from trackviz import avatar, kit, pose, strides
    from trackviz.io import skillcorner as sc
    from trackviz.viewer import data as bd

    w, t0 = CLIP, time.perf_counter()
    av = kit.dress(avatar.Avatar.build(device))
    win = bd.window_data(w, sc.read_match(w.match_id), av, sc.read_events(w.match_id),
                         sc.read_phases(w.match_id), pose.load_joints(w.match_id),
                         library=strides.Library.load())
    av, motion, off = win["avatar"], win["motion"], win["offside"]
    with torch.no_grad():
        drawn = np.concatenate([
            torch.cat([av.skin(m), av.skin(m, boots=True)], 1).cpu().numpy().astype(np.float32)
            for m in (motion[i:i + avatar.CHUNK] for i in range(0, len(motion), avatar.CHUNK))])
    front = np.frombuffer(base64.b64decode(off["front"]), np.int16).reshape(win["measured"].shape)
    vram = torch.cuda.max_memory_allocated() / 2 ** 30 if av.device.type == "cuda" else 0.0
    np.savez(out, vertices=drawn, ball=win["ball"], measured=win["measured"],
             touch=np.array([(c, s) for c, s, _ in win["touches"]]),
             kind=np.array([k for *_, k in win["touches"]]),
             line=np.array([np.nan if v is None else v for v in off["line"]]),
             by=np.array([str(b) for b in off["by"]]),
             attackers=np.array([" ".join(str(a[0]) for a in row) for row in off["attackers"]]),
             front=front, device=str(av.device), torch=torch.__version__,
             seconds=time.perf_counter() - t0, vram_gib=vram,
             ram_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
    print(f"built on {av.device} with torch {torch.__version__}: {len(drawn)} bodies of "
          f"{drawn.shape[1]} vertices in {time.perf_counter() - t0:.1f} s, kept in {out}")


def verdict(ok: bool, text: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {text}")
    return bool(ok)


def compare(first: str, second: str) -> None:
    """Each measure of the sheet between two kept builds."""
    a, b = (np.load(p) for p in (first, second))
    for name, d in ((first, a), (second, b)):
        print(f"{name}: {d['device']}, torch {d['torch']}, {float(d['seconds']):.1f} s, "
              f"{float(d['ram_gib']):.2f} GiB of memory and {float(d['vram_gib']):.2f} GiB of the "
              f"card's at most")
    gap = np.concatenate([np.linalg.norm(a["vertices"][i:i + 256] - b["vertices"][i:i + 256],
                                         axis=-1) for i in range(0, len(a["vertices"]), 256)])
    worst = np.unravel_index(gap.argmax(), gap.shape)
    p99, most = np.percentile(gap, 99) * 1000, gap.max() * 1000
    n = a["measured"].shape[1]
    passed = [verdict(p99 <= P99_MM and most <= MAX_MM,
                      f"the two builds' vertices lie {p99:.3f} mm apart at the 99th percentile "
                      f"(up to {P99_MM:.2f}) and {most:.3f} mm at most (up to {MAX_MM}), over "
                      f"{gap.size} vertices of {len(gap)} body-frames; median "
                      f"{np.median(gap) * 1000:.4f} mm; the largest on pose frame {worst[0] // n}, "
                      f"player slot {worst[0] % n}, vertex {worst[1]}")]
    same = a["touch"].shape == b["touch"].shape and bool((a["touch"] == b["touch"]).all()
                                                         and (a["kind"] == b["kind"]).all())
    passed.append(verdict(same, f"{len(a['touch'])} and {len(b['touch'])} touches, each on the "
                                f"same pose frame, of the same player and of the same kind"))
    one, other = ({(int(c), int(s), str(k)) for (c, s), k in zip(d["touch"], d["kind"])}
                  for d in (a, b))
    if one != other:
        print(f"      as (pose frame, player slot, kind), only in the first "
              f"{sorted(one - other)} and only in the second {sorted(other - one)}")
    apart = np.linalg.norm(a["ball"] - b["ball"], axis=-1) * 1000
    ball = apart.max()
    passed.append(verdict(ball <= MAX_MM, f"the ball as drawn lies {ball:.3f} mm apart at most "
                                          f"over {len(a['ball'])} pose frames (up to {MAX_MM}), "
                                          f"the largest on pose frame {apart.argmax()}"))
    both = np.isfinite(a["line"]) & np.isfinite(b["line"])
    line = np.abs(a["line"] - b["line"])[both].max() * 1000 if both.any() else 0.0
    reading = bool((a["by"] == b["by"]).all() and (a["attackers"] == b["attackers"]).all())
    passed.append(verdict(reading and line <= MAX_MM,
                          f"Law 11 reads the same on {int((a['by'] == b['by']).sum())} of "
                          f"{len(a['by'])} pose frames by what sets the line and on "
                          f"{int((a['attackers'] == b['attackers']).sum())} by who is in an "
                          f"offside position; the line {line:.3f} mm apart at most (up to "
                          f"{MAX_MM})"))
    seen = both[:, None] & (a["front"] > -32768) & (b["front"] > -32768)
    margin = np.abs((a["front"] / 100 - a["line"][:, None])
                    - (b["front"] / 100 - b["line"][:, None]))
    print(f"      the largest change of a player's margin to the line, read to the centimetre "
          f"the page carries: {np.nanmax(np.where(seen, margin, np.nan)) * 100:.1f} cm"
          if seen.any() else "      no line to read a margin against")
    print(f"{sum(passed)} of {len(passed)} hold")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    one = sub.add_parser("build")
    one.add_argument("--device", choices=("cuda", "cpu"))
    one.add_argument("out")
    two = sub.add_parser("compare")
    two.add_argument("first")
    two.add_argument("second")
    args = parser.parse_args()
    if args.mode == "build":
        build(args.device, args.out)
    else:
        compare(args.first, args.second)


if __name__ == "__main__":
    main()
