"""Locate external tools. Override with AIPCB_KICAD / AIPCB_FREEROUTING."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


class ToolMissing(RuntimeError):
    pass


def _first(env: str, candidates: list[str], what: str) -> Path:
    override = os.environ.get(env)
    for c in [override] if override else candidates:
        if Path(c).exists():
            return Path(c)
    raise ToolMissing(f"{what} not found; set {env}")


@lru_cache
def kicad_root() -> Path:
    return _first("AIPCB_KICAD", [
        "D:/program/KiCad/10.0",
        "C:/Program Files/KiCad/10.0",
        str(Path.home() / "AppData/Local/Programs/KiCad/10.0"),
    ], "KiCad 10")


def kicad_cli() -> Path:
    return kicad_root() / "bin/kicad-cli.exe"


def kicad_python() -> Path:
    return kicad_root() / "bin/python.exe"


def symbol_dir() -> Path:
    return kicad_root() / "share/kicad/symbols"


def footprint_dir() -> Path:
    return kicad_root() / "share/kicad/footprints"


@lru_cache
def freerouting() -> Path:
    return _first("AIPCB_FREEROUTING", ["D:/program/freerouting/freerouting-cli.exe"], "Freerouting CLI")
