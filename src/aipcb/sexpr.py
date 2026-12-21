"""Minimal S-expression reader/writer for KiCad files.

Lists are Python lists. Quoted strings are ``str``; bare atoms are ``Sym`` so
that a file can be read and written back without changing its meaning.
"""
from __future__ import annotations

import re


class Sym(str):
    """An unquoted atom (keyword, number, yes/no, uuid...)."""

    __slots__ = ()


_TOKEN = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))', re.S)
_UNESCAPE = {"n": "\n", "r": "\r", "t": "\t"}
_ESCAPE = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def loads(text: str) -> list:
    stack: list[list] = [[]]
    pos, end = 0, len(text.rstrip())
    while pos < end:
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"bad token at offset {pos}")
        pos = m.end()
        if m.group(1):
            stack.append([])
        elif m.group(2):
            if len(stack) == 1:
                raise ValueError(f"unexpected ')' at offset {pos}")
            done = stack.pop()
            stack[-1].append(done)
        elif m.group(4) is not None:
            stack[-1].append(Sym(m.group(4)))
        else:
            stack[-1].append(re.sub(r"\\(.)", lambda e: _UNESCAPE.get(e[1], e[1]), m.group(3), flags=re.S))
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("unbalanced or multiple top-level expressions")
    return stack[0][0]


def _atom(v) -> str:
    if isinstance(v, Sym):
        return str(v)
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    if isinstance(v, str):
        return '"' + "".join(_ESCAPE.get(c, c) for c in v) + '"'
    raise TypeError(f"cannot write {type(v)}")


def dumps(node, indent: int = 0) -> str:
    if not isinstance(node, list):
        return _atom(node)
    pad = "\t" * indent
    if not any(isinstance(x, list) for x in node):
        return pad + "(" + " ".join(_atom(x) for x in node) + ")"
    head, rest = [], list(node)
    while rest and not isinstance(rest[0], list):
        head.append(_atom(rest.pop(0)))
    lines = [pad + "(" + " ".join(head)]
    for x in rest:
        lines.append(dumps(x, indent + 1) if isinstance(x, list) else "\t" * (indent + 1) + _atom(x))
    lines.append(pad + ")")
    return "\n".join(lines)


def S(name: str, *items) -> list:
    return [Sym(name), *items]


def find(node: list, name: str) -> list | None:
    return next((x for x in node if isinstance(x, list) and x and x[0] == name), None)


def find_all(node: list, name: str) -> list[list]:
    return [x for x in node if isinstance(x, list) and x and x[0] == name]
