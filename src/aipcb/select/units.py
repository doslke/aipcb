"""Parse catalogue quantities such as ``1.1V@(800mA)`` or ``1.8V~2.4V`` to SI."""
from __future__ import annotations

import re
from typing import NamedTuple

PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
_CLEAN = str.maketrans({"\u2126": "Ω", "\u00b5": "u", "\u03bc": "u", "－": "-", "～": "~", "，": ",", "（": "(", "）": ")", " ": None})


class Quantity(NamedTuple):
    lo: float
    hi: float
    cond: str  # test condition after '@', kept because it limits what the value means


def _one(text: str, unit: str) -> float | None:
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(?:/(\d+))?([pnumkKMG]?)" + re.escape(unit), text)
    if not m:
        return None
    v = float(m[1]) / (float(m[2]) if m[2] else 1)
    # Round away binary noise so that 4.7 * 1e-6 compares equal however it was written.
    return float(f"{v * PREFIX[m[3]]:.9g}")


def parse(text: str | None, unit: str) -> Quantity | None:
    """None when absent or ambiguous (several values, unknown wording). Never guesses."""
    if not text:
        return None
    t = text.translate(_CLEAN)
    t, _, cond = t.partition("@")
    t = t.lstrip("±")
    parts = t.split("~")
    if len(parts) > 2 or not all(parts):
        return None
    if len(parts) == 2 and re.fullmatch(r"[+-]?\d+(\.\d+)?", parts[0]):  # "2~3.6V"
        parts[0] += re.sub(r"^[+-]?[\d.]+", "", parts[1])
    vals = [_one(p, unit) for p in parts]
    if any(v is None for v in vals):
        return None
    lo, hi = vals[0], vals[-1]
    return Quantity(lo, hi, cond.strip("()")) if lo <= hi else None


def fmt(v: float, unit: str) -> str:
    if v == 0 or unit in ("%", "", "mm", "P"):
        return f"{v:g}{unit}"
    for p, k in (("G", 1e9), ("M", 1e6), ("k", 1e3), ("", 1), ("m", 1e-3), ("u", 1e-6), ("n", 1e-9), ("p", 1e-12)):
        if abs(v) >= k * 0.9999999:
            return f"{v / k:.4g}{p}{unit}"
    return f"{v:g}{unit}"
