"""Independent check of catalogue values against manufacturers' part-number codes."""
from __future__ import annotations

import re

from .catalog import Part, load

_RMULT = {**{str(i): 10.0 ** i for i in range(8)}, "J": 0.1, "K": 0.01, "L": 0.001}


def _code3(c: str) -> float:  # 104 -> 100 nF, 4R7 -> 4.7 pF
    return float(c.replace("R", ".")) * 1e-12 if "R" in c else int(c[:2]) * 10.0 ** int(c[2]) * 1e-12


def _uniroyal(m):
    return {"resistance": int(m[2]) * _RMULT[m[3]], "tolerance": {"F": 1, "J": 5, "D": 0.5}[m[1]]}


def _yageo_r(m):
    t = m[2]
    unit = re.search(r"[RKM]", t)[0]
    v = float(t.replace(unit, ".").rstrip(".")) if not t.endswith(unit) else float(t[:-1])
    return {"resistance": v * {"R": 1, "K": 1e3, "M": 1e6}[unit], "tolerance": {"F": 1, "J": 5, "D": 0.5}[m[1]]}


def _samsung(m):
    return {"dielectric": {"A": "X5R", "B": "X7R", "C": "C0G", "F": "Y5V", "X": "X6S"}.get(m[1]), "capacitance": _code3(m[2]),
            "voltage": {"R": 4, "Q": 6.3, "P": 10, "O": 16, "A": 25, "L": 35, "B": 50, "C": 100, "D": 200, "E": 250}.get(m[3])}


def _murata(m):
    return {"dielectric": {"R7": "X7R", "R6": "X5R", "5C": "C0G", "C8": "X6S"}[m[1]],
            "voltage": {"0G": 4, "0J": 6.3, "1A": 10, "1C": 16, "1E": 25, "YA": 35, "1V": 35, "1H": 50, "2A": 100}.get(m[2]),
            "capacitance": _code3(m[3])}


def _yageo_c(m):
    return {"dielectric": {"X7R": "X7R", "X5R": "X5R", "NPO": "C0G"}[m[1]],
            "voltage": {"4": 4, "5": 6.3, "6": 10, "7": 16, "8": 25, "9": 50, "0": 100}.get(m[2]), "capacitance": _code3(m[3])}


FAMILIES = [
    ("resistor", "Uniroyal", re.compile(r"^\d{4}W[A-Z0-9]([FJD])(\d{3})([\dJKL])T\w+$"), _uniroyal),
    ("resistor", "Yageo", re.compile(r"^RC\d{4}([FJD])[RK]-(?:07|13|10|7W)(\d*[RKM]\d*)L$"), _yageo_r),
    ("mlcc", "Samsung", re.compile(r"^CL\d{2}([ABCFX])(\d{2}\d|\dR\d)[A-Z]([A-Z])[A-Z0-9]{6}$"), _samsung),
    ("mlcc", "muRata|Murata", re.compile(r"^GRM\w{3}(R7|R6|5C|C8)(\w{2})(\d{3}|\dR\d)[A-Z]\w+$"), _murata),
    ("mlcc", "YAGEO|Yageo", re.compile(r"^CC\d{4}[A-Z]{2}(X7R|X5R|NPO)(\d)BB(\d{3}|\dR\d)$"), _yageo_c),
]


def check(part: Part) -> tuple[int, list[str]] | None:
    """(values compared, disagreements), or None when the part number is not decodable."""
    for cat, maker, rx, decode in FAMILIES:
        if cat != part.category or not re.search(maker, part.mfr, re.I) and maker != "Uniroyal":
            continue
        if maker == "Uniroyal" and "uni" not in part.mfr.lower():
            continue
        m = rx.match(part.mpn)
        if not m:
            continue
        n, bad = 0, []
        for k, want in decode(m).items():
            got = part.params.get(k)
            if want is None or got is None:
                continue
            n += 1
            same = got.upper().replace("NP0", "C0G") == want if isinstance(want, str) else abs(got - want) <= 1e-6 * max(abs(want), 1e-15)
            if not same:
                bad.append(f"{part.code} {part.mpn}: {k} catalogue={got} part number={want}")
        return n, bad
    return None


def audit() -> dict[str, tuple[int, int, list[str]]]:
    out = {}
    for cat in ("resistor", "mlcc"):
        parts = vals = 0
        bad: list[str] = []
        for p in load(cat):
            r = check(p)
            if r:
                parts, vals = parts + 1, vals + r[0]
                bad += r[1]
        out[cat] = (parts, vals, bad)
    return out
