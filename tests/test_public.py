"""What the public repository carries, and that it names nothing of where it was made: no path on
a machine, no environment or graphics card, no person, no pointer to a document that does not
ship, and no Spanish.
SHIPS and PRIVATE class every tracked file, the longest entry that holds a file deciding, and the
public repository is built from the files that ship. Every shipped text file is read for the names
and for its pointers, each of which has to name a file or a folder that ships; a document's every
line, and a script's comments and, in a Python script, its strings, are read for Spanish. The
preregistration sheets and their dated deviations ship as their sha256 fixes them and are not read.
The author signs the pages a reader meets first (SIGNED) and nothing else, the code least of all.
This file is left out of the sweep, since it names what it looks for; the cases below seed one
finding of each kind and pass a clean line, so the sweep is shown to catch and to let through."""
import io
import re
import subprocess
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
THIS = "tests/test_public.py"
# what the public repository carries, a file or a folder each, and what stays private inside it;
# a file takes the class of the longest entry that holds it
SHIPS = ("README.md", "LICENSE.md", "pyproject.toml", ".gitignore", ".github/", "src/", "tests/",
         "rebuild.py", "docs/architecture.md", "docs/layers.md", "docs/render3d.md",
         "docs/your_model.md", "docs/brand/", "docs/figures/", "docs/data_specs/",
         "docs/prototypes/", "docs/research/checks/", "docs/site/", "zensical.toml")
PRIVATE = ("idea.md", "public.py", "docs/.gitignore", "docs/to-do.md", "docs/pitch.md",
           "docs/notes/", "docs/research/", "docs/data_specs/data_contract.md",
           "docs/prototypes/viewer3d/BRIEF.md", "docs/prototypes/words/BRIEF.md",
           "docs/research/checks/model_use.py",
           "docs/research/checks/unravel_pressing_intensity.patch",
           "docs/research/checks/unravel_pressing_intensity_pr.md")
SCRIPTS = (".py", ".sh", ".html", ".js")
BINARY = (".png", ".ttf")
KEPT = re.compile(r"\.prereg\.md$|deviation-\d{4}-\d\d-\d\d\.md$")
# the pages that may name the author, with the repository's address
SIGNED = ("README.md", "docs/your_model.md", "docs/site/pages/", "zensical.toml")
# what a script writes, read for the names and the pointers alone, since it quotes the data
WRITTEN = re.compile(r"\.(txt|json|csv)$|^docs/data_specs/\w+\.md$")
# a file that names one which does not ship, and the pointer it may carry for it: a check that reads
# a reference kept out, and the site's navigation, whose reference pages its build writes
READS = {"docs/research/checks/own_model.py": "viz_refs", "zensical.toml": "trackviz."}
NAMES = {
    "a path on a machine": r"/home/\w|/Users/\w|[A-Za-z]:\\Users|/mnt/[a-z]/|OneDrive",
    "an environment or a card": r"(?i:\bconda\b|\bwslg?2?\b)|\bRTX\b",
    "a person": r"(?i:\bjaime\b|\boriol\b)",
    "an email address": r"[\w.+-]+@[A-Za-z][\w-]*\.[A-Za-z]{2,}",
    "the working notes": (r"(?i:decision\s+register|\bregistro\b|\bdata\s+contract\b"
                          r"|\bmodel\s+inventory\b)|\bidea\.md|\bto-do\b|\.claude/|\bsota/"),
    "a numbered rule, gotcha or request": (r"(?i:\b(?:rules?|gotchas?|traps?|requests?|briefs?)"
                                           r"\s+\d)"),
}
NAMED = {what: re.compile(p) for what, p in NAMES.items()}
COPYRIGHT = re.compile(r"\s*Copyright\b")
# a path from the root, a path from docs/ as the documents write them, and a document by its name
DOC = re.compile(r"\bdocs/[\w./*-]+")
REL = re.compile(r"(?<![\w/.-])(?:research|prototypes|data_specs|notes|brand|figures)/[\w./*-]*")
MD = re.compile(r"([\w.-]+\.md)\b")
# Spanish: an accented letter outside the authors' names the code cites, or two of its function
# words in one line of a comment or a string; words English or the code also use are left out
AUTHORS = ("Arbués", "Fernández", "Léo", "Carré")
ACCENT = re.compile(r"[ñáéíóú¿¡]", re.I)
WORDS = re.compile(r"\b(que|cada|desde|una|los|las|para|por|con|pero|como|cuando|donde|entre|sobre"
                   r"|este|esta|esto|hay|muy|porque|nunca|siempre|todo|nada|solo|del|el|la|lo|se"
                   r"|es|su|de|en)\b", re.I)
MARKUP = re.compile(r"/\*.*?\*/|<!--.*?-->|//[^\n]*", re.S)
COMMENTS = {".html": MARKUP, ".js": MARKUP, ".sh": re.compile(r"#[^\n]*")}


def shipped(path: str, ships: tuple = SHIPS, private: tuple = PRIVATE) -> bool | None:
    """True if the public repository carries `path`, False if it stays private, and None if
    neither list holds it or both hold it at the same length."""
    held = [e for e in ships + private if path == e or (e.endswith("/") and path.startswith(e))]
    if not held or set(ships) & set(private) & set(held):
        return None
    return max(held, key=len) in ships


def git(*args: str) -> list[str]:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if done.returncode:
        pytest.skip("not a git checkout")
    return done.stdout.split()


def prose(name: str, text: str) -> list[tuple[int, str]]:
    """Each line of a script's comments, and of a Python script's strings too, with its line
    number; a comment that runs over several lines gives each of them."""
    if not name.endswith(".py"):
        return [(text.count("\n", 0, m.start()) + 1 + k, line)
                for m in COMMENTS[Path(name).suffix].finditer(text)
                for k, line in enumerate(m.group().split("\n"))]
    kept = (tokenize.COMMENT, tokenize.STRING, tokenize.FSTRING_MIDDLE)
    return [(t.start[0] + k, line)
            for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type in kept
            for k, line in enumerate(t.string.split("\n"))]


def pointers(line: str, files: set[str]) -> list[str]:
    """The paths in one line that name no file or folder of `files`, and the documents it names
    that do not ship."""
    paths = [p.rstrip(".,") for p in DOC.findall(line) + ["docs/" + p for p in REL.findall(line)]]
    out = [p for p in paths if "*" not in p and p not in files
           and not any(f.startswith(p.rstrip("/") + "/") for f in files)]
    documents = {Path(f).name for f in files if f.endswith(".md")}
    return out + [m for m in MD.findall(line) if m not in documents
                  and not any(p.endswith(m) for p in out)]


def findings(name: str, text: str, files: set[str]) -> list[str]:
    """Every finding in one shipped file, `name` its path from the root and `files` every path
    that ships: what it names, where."""
    document = name.endswith(".md") and not WRITTEN.search(name)
    out = []
    for n, line in enumerate(text.split("\n"), 1):
        out += [f"{name}:{n}: {what}" for what, p in NAMED.items() if p.search(line) and not (
            what == "a person" and (name.startswith(SIGNED)
                                    or name == "LICENSE.md" and COPYRIGHT.match(line)))]
        out += [f"{name}:{n}: a pointer to {p}" for p in pointers(line, files)
                if READS.get(name, "\0") not in p]
        bare = line
        for author in AUTHORS:
            bare = bare.replace(author, "")
        if (document or name.endswith(SCRIPTS)) and ACCENT.search(bare):
            out.append(f"{name}:{n}: an accented letter")
    lines = (enumerate(text.split("\n"), 1) if document
             else prose(name, text) if name.endswith(SCRIPTS) else [])
    out += [f"{name}:{n}: Spanish" for n, line in lines
            if len({w.lower() for w in WORDS.findall(line)}) >= 2]
    return out


def test_every_tracked_file_ships_or_stays_private():
    unclassed = [p for p in git("ls-files") if shipped(p) is None]
    assert not unclassed, "\n".join(unclassed)


@pytest.mark.parametrize("path, ships, private, kind", [
    ("src/trackviz/style.py", SHIPS, PRIVATE, True),
    ("docs/prototypes/viewer3d/BRIEF.md", SHIPS, PRIVATE, False),
    ("docs/research/checks/marking.py", SHIPS, PRIVATE, True),
    ("docs/research/new_notes.md", SHIPS, PRIVATE, False),
    ("notes.txt", SHIPS, PRIVATE, None),
    ("docs/a.md", ("docs/a.md",), ("docs/a.md",), None),
    ("docs/a/b.md", ("docs/a/",), ("docs/a/",), None),
])
def test_a_file_takes_one_class(path, ships, private, kind):
    assert shipped(path, ships, private) is kind


def test_what_ships_names_nothing_private():
    files = {p for p in git("ls-files") if shipped(p)}
    read = [p for p in sorted(files) if p != THIS and not KEPT.search(p)
            and not p.endswith(BINARY)]
    found = [f for p in read for f in findings(p, (ROOT / p).read_text(encoding="utf-8"), files)]
    assert len(read) > 200 and not found, "\n".join(found)


@pytest.mark.parametrize("name, line", [
    ("src/a.py", "# read from /home/someone/data"),
    ("src/a.py", '"""Set up in a conda env."""'),
    ("src/a.py", "# timed on the RTX card"),
    ("src/a.py", "# as Jaime asked"),
    ("src/a.py", "# the decision register, 1 Dec"),
    ("src/a.py", "# see idea.md"),
    ("src/a.py", "# by the chord (rule 49)"),
    ("src/a.py", "# the mirrored events (gotcha 12)"),
    ("tests/a.py", '"""Gotcha 19, on every match."""'),
    ("src/a.py", "# timed in wsl, with Conda"),
    ("src/a.py", "# as jaime asked"),
    ("src/a.py", "# left for brief 12 (trap 4)"),
    ("src/a.py", "# the paper (research/sota/a.pdf)"),
    ("tests/a.py", '"""How many there are is the Data contract\'s to pin."""'),
    ("src/a.py", "# the viewer's reading (request 6)"),
    ("src/a.py", "# as the layer's card in docs/research/model_inventory.md says"),
    ("src/a.py", "# drawn as the brief asks (BRIEF.md)"),
    ("src/a.py", "# Law 11 (docs/research/sota/Law11.md)"),
    ("src/a.py", '"""("cada una desde que se toma")."""'),
    ("src/a.html", "<!-- el pase que se da -->"),
    ("src/a.py", "# la presión"),
    ("docs/research/checks/a.py", "# the slide (docs/research/viz_refs/a.png)"),
    ("src/a.py", "# the colour Oriol chose"),
    ("LICENSE.md", "Written by someone <someone@example.org>."),
    ("docs/layers.md", "Which model is behind it is in `research/model_inventory.md`, section 2."),
    ("docs/render3d.md", "Its check is `prototypes/viewer3d/check_gone.py`."),
    ("docs/render3d.md", '"como si fuera el FIFA", in those words'),
    ("docs/architecture.md", "The joints (`notes/skillcorner_articles.md`)."),
    (".gitignore", "# what the prototypes write (docs/prototypes/viewer3d/BRIEF.md)"),
    ("docs/layers.md", "Copyright by Jaime, who chose the red."),
    ("docs/research/checks/a.py", "# cloned from github.com/jaime-oriol/trackviz"),
    ("docs/site/a.py", "# as Jaime's site shows it"),
    ("README.md", "Run it in a conda env."),
])
def test_a_seeded_finding_is_caught(name, line):
    assert findings(name, line + "\n", {"README.md", "docs/prototypes/viewer3d/check_page.py"})


@pytest.mark.parametrize("name, line", [
    ("src/a.py", "# Fernández & Bornn 2018 and Arbués-Sangüesa et al. 2020"),
    ("src/a.py", "# as accessible_space_passes.py measures (docs/research/checks/a.txt)"),
    ("src/a.html", "const el = pool.get(key); let lo = 0;  // el, the tag the key holds"),
    ("src/a.py", "# the events un-mirrored, et al."),
    ("docs/research/checks/own_model.py", "SLIDE = ROOT / 'docs/research/viz_refs/a.png'"),
    ("src/a.py", "# what the audit writes (docs/data_specs/sample_sizes.md)"),
    ("LICENSE.md", "Copyright (c) 2026 Jaime Oriol"),
    ("README.md", "I'm [Jaime Oriol](https://github.com/jaime-oriol)."),
    ("docs/your_model.md", "Clone https://github.com/jaime-oriol/trackviz first."),
    ("docs/site/pages/a.md", "Built by [Jaime Oriol](https://github.com/jaime-oriol)."),
    ("src/a.html", "import 'https://cdn.jsdelivr.net/npm/three@0.186.1/build/three.module.js';"),
    ("docs/render3d.md", "Read by `check_page.py` (`prototypes/viewer3d/check_page.py`, "
                         "`research/checks/a.txt`, `research/checks/`), as Fernández reads it."),
    ("docs/layers.md", "How full each field is lives in `data_specs/sample_sizes.md`."),
])
def test_a_clean_line_passes(name, line):
    files = {"README.md", "docs/data_specs/sample_sizes.md", "docs/research/checks/a.txt",
             "docs/prototypes/viewer3d/check_page.py"}
    assert not findings(name, line + "\n", files)
