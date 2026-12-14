"""Run the code a document prints, as it prints it.

Every fenced block of a Markdown file, in order and in one shell, so a folder entered, a variable
set or an environment activated in one block holds in the next, as it does for a reader who copies
them.

A block with a title (```python title="draw.py") is written to the file it names, a bash block is
run, and a Python block with no title is given to `python`. A block of any other kind with no title
is left out, and so is one fenced as `text`, what a command prints. The run stops at the first
command that fails. `--swap` puts another address where the document prints one, a local copy of a
repository that is not published yet say, and has to find it.

    python docs/research/checks/printed_code.py docs/your_model.md --into DIR
    python docs/research/checks/printed_code.py README.md --into DIR --swap URL PATH
    python docs/research/checks/printed_code.py README.md --print      # the script, not run
"""
import argparse
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

BLOCK = re.compile(r'^```(\w+)(?: title="([^"]+)")?[^\n]*\n(.*?)^```$', re.M | re.S)
END = "_END_OF_THE_PRINTED_BLOCK_"


class Block(NamedTuple):
    """One fenced block: its language, the file it names, "" for none, and its text."""

    language: str
    title: str
    text: str


def blocks(markdown: str) -> list[Block]:
    """The fenced blocks of a document that carry a language, in order."""
    return [Block(*(part or "" for part in m.groups())) for m in BLOCK.finditer(markdown)]


def script(markdown: str) -> str:
    """The document's blocks as one bash script that stops at the first failure and prints each
    command as it runs it."""
    out = ["set -eo pipefail"]
    for b in blocks(markdown):
        if b.title:
            out.append(f"cat > '{b.title}' <<'{END}'\n{b.text}{END}")
        elif b.language == "bash":
            out += [f"set -x\n{b.text.rstrip()}", "{ set +x; } 2>/dev/null"]
        elif b.language == "python":
            out.append(f"python - <<'{END}'\n{b.text}{END}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("document", type=Path)
    ap.add_argument("--into", type=Path, help="the folder to run it in, made if it is not there")
    ap.add_argument("--swap", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    ap.add_argument("--print", action="store_true", help="print the script and run nothing")
    args = ap.parse_args()
    markdown = args.document.read_text(encoding="utf-8")
    text = script(markdown)
    for old, new in args.swap:
        if old not in text:
            raise SystemExit(f"{args.document} prints no {old!r}")
        text = text.replace(old, new)
    if args.print or args.into is None:
        print(text, end="")
        return
    args.into.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(["bash", "-c", text], cwd=args.into)
    print(f"{args.document}: {len(blocks(markdown))} blocks, exit {done.returncode}")
    raise SystemExit(done.returncode)


if __name__ == "__main__":
    main()
