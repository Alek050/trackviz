"""The package's docstrings as the documentation site reads them, with no change to the source.

mkdocstrings takes each docstring as Markdown, where an aligned list, a name, two spaces or more
and its words, runs together into one paragraph, and where a name in backticks points nowhere. This
griffe extension (`zensical.toml`) writes the first as a Markdown list and links the second to the
object's place in the reference, for every public object of the package that has a docstring."""
from __future__ import annotations

import re
from collections.abc import Iterator

from griffe import Extension, Module, Object

ROW = re.compile(r"^ {0,3}(\S(?:.*?\S)?) {2,}(\S.*)$")
NAME = re.compile(r"(?<![\[`])`([A-Za-z_][\w.]*)(\(\))?`(?![`\]])")
# code in backticks, or the two brackets that would read as a link outside it, `[byte][value]` say
BRACKETS = re.compile(r"(`[^`]*`)|\]\[")


def listed(text: str) -> str:
    """The text with each block of aligned rows as a Markdown list, a row's later lines joined to
    it; any other block, code included, as it is."""
    blocks = []
    for block in text.split("\n\n"):
        rows, at = [], None
        for line in block.split("\n"):
            m = ROW.match(line)
            if m and at in (None, m.start(2)):
                at = m.start(2)
                rows.append([m[1], m[2]])
            elif rows and len(line) - len(line.lstrip()) == at:
                rows[-1][1] += " " + line.strip()
            else:
                rows = []
                break
        blocks.append("\n".join(f"- `{name}` {words}" for name, words in rows)
                      if len(rows) > 1 else block)
    return "\n\n".join(blocks)


def documented(obj: Object) -> Iterator[Object]:
    """The object and everything public under it that has a docstring, which the reference shows."""
    yield obj
    for name, member in obj.members.items():
        if not member.is_alias and not name.startswith("_") and (
                member.docstring or member.is_module):
            yield from documented(member)


def linked(text: str, obj: Object, known: set[str]) -> str:
    """The text with each name in backticks linked to the object it names, read as Python would
    from inside `obj`: its own members, its module's, the package's, or a whole path. Brackets
    side by side in the prose stay brackets."""
    module = obj if obj.is_module else obj.module
    inside = [obj.path, *([obj.parent.path] if obj.parent else []), module.path, "trackviz"]

    def link(m: re.Match) -> str:
        path = next((p for p in [m[1], *(f"{i}.{m[1]}" for i in inside)] if p in known), None)
        return m[0] if path in (None, obj.path) else f"[{m[0]}][{path}]"
    return "\n".join(line if line.startswith("    ") else
                     NAME.sub(link, BRACKETS.sub(lambda m: m[1] or r"]\[", line))
                     for line in text.split("\n"))


class Docstrings(Extension):
    """Rewrites every documented object's docstring once the whole package is read."""

    def on_package(self, *, pkg: Module, **kwargs: object) -> None:
        if pkg.name != "trackviz":
            return
        objects = list(documented(pkg))
        known = {o.path for o in objects if o.docstring}
        for o in objects:
            if o.docstring:
                o.docstring.value = linked(listed(o.docstring.value), o, known)
