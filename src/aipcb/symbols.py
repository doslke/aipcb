"""Read symbols from the KiCad libraries. The only source of pin numbers."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import config
from .sexpr import find, find_all, loads


@dataclass(frozen=True)
class Pin:
    number: str
    name: str
    etype: str
    x: float
    y: float
    angle: int  # direction from the connection point into the body, Y up
    hidden: bool


@dataclass(frozen=True)
class Symbol:
    lib_id: str
    node: list  # flattened, ready to embed in lib_symbols
    pins: tuple[Pin, ...]

    def prop(self, name: str) -> str:
        return next((p[2] for p in find_all(self.node, "property") if p[1] == name), "")


class SymbolError(ValueError):
    pass


@lru_cache
def _lib_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _raw(path: Path, name: str) -> list:
    """Parse one top-level symbol without parsing the whole (large) library."""
    text = _lib_text(path)
    m = re.search(r'^\t\(symbol "' + re.escape(name) + r'"$.*?^\t\)$', text, re.S | re.M)
    if not m:
        raise SymbolError(f"symbol {name!r} not in {path.name}")
    return loads(m.group(0))


def _flatten(path: Path, name: str) -> list:
    node = _raw(path, name)
    ext = find(node, "extends")
    if not ext:
        return node
    base = copy.deepcopy(_flatten(path, ext[1]))
    base[1] = name
    for unit in find_all(base, "symbol"):
        unit[1] = name + unit[1][len(ext[1]):]
    for prop in find_all(node, "property"):
        i = next((i for i, p in enumerate(base) if isinstance(p, list) and p[0] == "property" and p[1] == prop[1]), None)
        if i is None:
            last = max(i for i, p in enumerate(base) if isinstance(p, list) and p[0] == "property")
            base.insert(last + 1, prop)
        else:
            base[i] = prop
    return base


def _hidden(pin: list) -> bool:
    h = find(pin, "hide")
    return bool(h and (len(h) == 1 or h[1] == "yes")) or "hide" in [x for x in pin if isinstance(x, str)]


@lru_cache
def load(lib_id: str) -> Symbol:
    lib, _, name = lib_id.partition(":")
    path = config.symbol_dir() / f"{lib}.kicad_sym"
    if not path.exists():
        raise SymbolError(f"no symbol library {lib!r}")
    node = _flatten(path, name)
    pins = []
    for unit in find_all(node, "symbol"):
        for p in find_all(unit, "pin"):
            at = find(p, "at")
            pins.append(Pin(find(p, "number")[1], find(p, "name")[1], str(p[1]),
                            float(at[1]), float(at[2]), int(float(at[3])), _hidden(p)))
    node = copy.deepcopy(node)
    node[1] = lib_id
    return Symbol(lib_id, node, tuple(pins))
