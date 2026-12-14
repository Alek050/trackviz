"""The documentation site: its pages gathered from where each fact is kept, its gallery drawn by the
code it prints, and the whole built by Zensical in strict mode, where any warning stops it.

The pages are in docs/site/pages. Into build/docs, which git ignores, go those pages; the README's
installation, quick start and 3D commands where a page asks for them (`<!-- README: ... -->`); the
guide to a model of one's own (docs/your_model.md); a page of the reference for each module the
configuration lists, read off its docstrings (docs/site/docstrings.py); the gallery's pictures, each
saved by the block of code above it; and the 3D page of one goal, which the viewer builds on a
machine with the body pose and which carries the provider's data, so it stays out of git:

    python -m trackviz.viewer 1996435 20867 21351 --out build/lolley_goal.html
    python docs/site/build.py              # into build/site, its pages opened from disk
    python docs/site/build.py --serve      # and served on this machine, http://localhost:8000
"""
import argparse
import http.server
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import tomllib
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT, SITE = ROOT / "build/docs", ROOT / "build/site"
CLIP = ROOT / "build/lolley_goal.html"
CONFIG = tomllib.loads((ROOT / "zensical.toml").read_text())["project"]
sys.path.insert(0, str(ROOT / "docs/research/checks"))
from printed_code import blocks  # noqa: E402

ASKED = re.compile(r"^<!-- README: ([^,\n]+)(, code)? -->$", re.M)
PICTURE = re.compile(r"!\[[^\]]*\]\((gallery/[\w-]+\.png)\)")
# the guide's links as the site holds them, the two documents it does not carry in the repository
DOCS = CONFIG["repo_url"] + "/blob/main/docs"
GUIDE_LINKS = {"[README](../README.md)": "[quick start](start.md)",
               "(architecture.md)": f"({DOCS}/architecture.md)",
               "(layers.md)": f"({DOCS}/layers.md)"}


def section(markdown: str, title: str, code: bool = False) -> str:
    """The text under a second-level heading of a document, or its blocks of code alone."""
    found = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", markdown, re.M | re.S)
    if not found:
        raise SystemExit(f'README.md has no section "{title}"')
    text = found[1].strip()
    return "\n\n".join(f"```{b.language}\n{b.text}```" for b in blocks(text)) if code else text


def modules(nav: list) -> list[str]:
    """Every module the navigation lists in the reference, from its pages' names."""
    out = []
    for entry in nav:
        for value in entry.values():
            out += modules(value) if isinstance(value, list) else (
                [Path(value).stem] if value.startswith("reference/") else [])
    return out


def gather(clip: Path) -> None:
    """The pages into OUT, each with what it takes from elsewhere in its place."""
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(HERE / "pages", OUT)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for page in OUT.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        page.write_text(ASKED.sub(lambda m: section(readme, m[1], bool(m[2])), text),
                        encoding="utf-8")
    guide = (ROOT / "docs/your_model.md").read_text(encoding="utf-8")
    for link, there in GUIDE_LINKS.items():
        if link not in guide:
            raise SystemExit(f"docs/your_model.md has no link {link}")
        guide = guide.replace(link, there)
    (OUT / "your_model.md").write_text(f"---\nhide:\n  - navigation\n---\n\n{guide}",
                                       encoding="utf-8")
    shutil.copytree(ROOT / "docs/figures", OUT / "figures")
    for logo in ("logo-horizontal-on-dark", "mark-on-dark"):
        shutil.copy(ROOT / "docs/brand" / f"trackviz-{logo}.svg", OUT / "assets")
    (OUT / "reference").mkdir()
    for name in modules(CONFIG["nav"]):
        # the heading is where a link to the module itself lands
        (OUT / f"reference/{name}.md").write_text(f"# {name} {{ #{name} }}\n\n::: {name}\n")
    if not clip.exists():
        raise SystemExit(f"no 3D page at {clip}: build it as this script's docstring says")
    (OUT / "viewer").mkdir()
    shutil.copy(clip, OUT / "viewer/goal.html")
    mhr = next(f for f in importlib.metadata.files("mhr") if f.name == "LICENSE")
    shutil.copy(mhr.locate(), OUT / "viewer/MHR-LICENSE.txt")


def draw() -> int:
    """The gallery's blocks of code run in order, as a reader runs them, in the folder of their
    pictures; each picture has to be saved by the block above it. How many were drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text = (OUT / "gallery.md").read_text(encoding="utf-8")
    (OUT / "gallery").mkdir()
    os.chdir(OUT / "gallery")
    space: dict = {}
    at = drawn = 0
    for b in blocks(text):
        start = text.index(b.text, at)
        at = start + len(b.text)
        exec(compile(b.text, f"gallery.md, block at {start}", "exec"), space)
        plt.close("all")
        shown = PICTURE.search(text[at:].split("```", 2)[1])
        if shown is None:
            continue
        if not (OUT / shown[1]).exists() or f'"{Path(shown[1]).name}"' not in b.text:
            raise SystemExit(f"{shown[1]} is not what the code above it draws")
        drawn += 1
    os.chdir(ROOT)
    if drawn != len(PICTURE.findall(text)):
        raise SystemExit(f"{drawn} pictures drawn of the {len(PICTURE.findall(text))} shown")
    return drawn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", type=Path, default=CLIP, help="the 3D page the site shows")
    ap.add_argument("--serve", action="store_true", help="serve the site on this machine")
    args = ap.parse_args()
    gather(args.clip.resolve())
    print(f"{draw()} pictures drawn", flush=True)
    subprocess.run(["zensical", "build", "--strict", "--clean"], cwd=ROOT, check=True)
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"{SITE / 'index.html'}, {size:,} bytes in all")
    if args.serve:
        handler = partial(http.server.SimpleHTTPRequestHandler, directory=SITE)
        http.server.ThreadingHTTPServer(("localhost", 8000), handler).serve_forever()


if __name__ == "__main__":
    main()
