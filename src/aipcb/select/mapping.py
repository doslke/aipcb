"""Catalogue part -> KiCad symbol and footprint. Unsure means no mapping."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import NamedTuple

from .. import config, symbols
from ..design.chips import CHIPS
from ..sexpr import find_all, loads
from .catalog import DATA, Part

_METRIC = {"01005": "0402", "0201": "0603", "0402": "1005", "0603": "1608", "0805": "2012", "1206": "3216",
           "1210": "3225", "1812": "4532", "2010": "5025", "2512": "6332"}
_CAP_ONLY = {"1808": "4520", "2220": "5750"}


def _chips(lib: str, prefix: str, sizes: dict[str, str]) -> dict[str, str]:
    return {k: f"{lib}:{prefix}_{k}_{v}Metric" for k, v in sizes.items()}


_IND = {k: v for k, v in _METRIC.items() if k in ("0402", "0603", "0805", "1206", "1210", "1812")} | {"1008": "2520"}
_DIODE = {"SMA": "D_SMA", "SMB": "D_SMB", "SMC": "D_SMC", "DO-214AC": "D_SMA", "DO-214AA": "D_SMB", "DO-214AB": "D_SMC",
          "SOD-123": "D_SOD-123", "SOD-123F": "D_SOD-123F", "SOD-123FL": "D_SOD-123F", "SOD-323": "D_SOD-323",
          "SOD-323F": "D_SOD-323F", "SOD-523": "D_SOD-523", "SOD-923": "D_SOD-923"}
_DIODE = {k: f"Diode_SMD:{v}" for k, v in _DIODE.items()}
_TANT = {k: f"Capacitor_Tantalum_SMD:CP_EIA-{v}" for k, v in {
    "3216-18": "3216-18_Kemet-A", "3528-21": "3528-21_Kemet-B", "6032-28": "6032-28_Kemet-C",
    "7343-31": "7343-31_Kemet-D", "7343-43": "7343-43_Kemet-X"}.items()}


class Mapped(NamedTuple):
    symbol: str
    footprint: str


def _diode_package(p: str) -> str:
    m = re.fullmatch(r"([^()]+)(?:\(([^()]+)\))?", p)
    names = [n for n in (m.groups() if m else (p,)) if n]
    hits = {_DIODE.get(n) for n in names}
    return hits.pop() or "" if len(hits) == 1 else ""


def _generic(p: Part) -> Mapped | None:
    c, pkg = p.category, p.package
    if c == "resistor":
        fp = _chips("Resistor_SMD", "R", _METRIC).get(pkg)
        return fp and Mapped("Device:R", fp)
    if c == "mlcc":
        fp = _chips("Capacitor_SMD", "C", _METRIC | _CAP_ONLY).get(pkg)
        return fp and Mapped("Device:C", fp)
    if c == "tantalum":
        m = re.fullmatch(r"CASE-\w-(\d{4}-\d\d)\(mm\)", pkg)
        fp = m and _TANT.get(m[1])
        return fp and Mapped("Device:C_Polarized", fp)
    if c == "inductor":
        fp = _chips("Inductor_SMD", "L", _IND).get(pkg)
        # Two series whose size code is part of both the part number and the KiCad footprint name.
        m = re.match(r"(FNR|SWPA)(\d{4}S)", p.mpn)
        if m and re.search("cjiang" if m[1] == "FNR" else "Sunlord", p.mfr):
            name = f"Inductor_SMD:L_{'Changjiang_FNR' if m[1] == 'FNR' else 'Sunlord_SWPA'}{m[2]}"
            fp = name if footprint_pads(name) == ("1", "2") else None
        return fp and Mapped("Device:L", fp)
    if c == "led":
        fp = _chips("LED_SMD", "LED", {k: _METRIC[k] for k in ("0402", "0603", "0805", "1206")}).get(pkg)
        return Mapped("Device:LED", fp) if fp and p.params.get("config") == "Discrete Diode" else None
    if c == "schottky":
        fp = _diode_package(pkg)
        return Mapped("Device:D_Schottky", fp) if fp and p.params["config"] in ("1 Independent", "Standalone") else None
    if c == "tvs":
        fp = _diode_package(pkg)
        if not fp or p.params.get("channels", 1) != 1:
            return None
        sym = {"Unidirectional": "Device:D_Zener", "Bidirectional": "Device:D_TVS"}.get(p.params["polarity"])
        return sym and Mapped(sym, fp)
    if c == "ptc":
        fp = _chips("Fuse", "Fuse", {k: _METRIC[k] for k in ("0402", "0603", "0805", "1206", "1210", "1812")}).get(pkg)
        return fp and Mapped("Device:Fuse", fp)
    return None


# -- integrated circuits: the part number must match a KiCad symbol name ------
_SUFFIX = r"(?:-?TRG1|-?TR-G1|-?T/?R|/TR|-T|-7|#?PBF|#TRPBF|-REEL7?)?"
IC_CATEGORIES = {"ldo": ("Regulator_Linear",), "buck": ("Regulator_Switching",), "mcu": ("MCU_",), "temp_sensor": ("Sensor_Temperature",)}


@lru_cache
def symbol_index() -> dict[str, list[str]]:
    """Library -> symbol names, for the libraries used by IC categories."""
    root = str(config.symbol_dir())
    cache = DATA / "symbols.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("root") == root:
            return d["libs"]
    pre = tuple(p for v in IC_CATEGORIES.values() for p in v)
    libs = {f.stem: re.findall(r'^\t\(symbol "([^"]+)"', f.read_text(encoding="utf-8"), re.M)
            for f in sorted(config.symbol_dir().glob("*.kicad_sym")) if f.stem.startswith(pre)}
    DATA.mkdir(exist_ok=True)
    cache.write_text(json.dumps({"root": root, "libs": libs}), encoding="utf-8")
    return libs


@lru_cache
def _ic_patterns(category: str) -> dict[str, list[tuple[re.Pattern, str]]]:
    """Patterns grouped by the first four characters to keep matching fast."""
    out: dict[str, list] = {}
    for lib, names in symbol_index().items():
        if not lib.startswith(IC_CATEGORIES[category]):
            continue
        for n in names:
            if len(n) < 5:
                continue
            # A lower-case x in a KiCad name stands for "any ordering character".
            rx = re.compile("".join("[A-Z0-9]" if ch == "x" else re.escape(ch) for ch in n) + _SUFFIX)
            out.setdefault(n[:4], []).append((rx, f"{lib}:{n}"))
    return out


class Package(NamedTuple):
    family: str
    pins: int
    body: tuple[float, float] | None


def read_package(text: str) -> Package | None:
    """Understands both JLCPCB package names and KiCad footprint names."""
    t = text.upper().replace(" ", "")
    fixed = {"SOT-25": ("SOT-23", 5), "SOT-26": ("SOT-23", 6), "SOT-23": ("SOT-23", 3), "SOT-223": ("SOT-223", 3),
             "SOT-223-4": ("SOT-223", 3), "SOT-89": ("SOT-89", 3), "SOT-23(TO-236)": ("SOT-23", 3)}
    if t in fixed:
        return Package(*fixed[t], None)
    m = re.match(r"(TSOT-23|SOT-23|SOT-223|SOT-89|LQFP|TQFP|TSSOP|SSOP|SOIC|SOP|SO|MSOP|UFQFPN|VFQFPN|VQFN|WQFN|QFN|DFN|WSON|VSON)"
                 r"-(\d+)L?(?=$|[-_(])(.*)", t)
    if not m:
        return None
    fam = {"SO": "SOIC", "SOP": "SOIC", "UFQFPN": "QFN", "VFQFPN": "QFN", "VQFN": "QFN", "WQFN": "QFN", "WSON": "DFN", "VSON": "DFN"}.get(m[1], m[1])
    b = re.search(r"(\d+(?:\.\d+)?)X(\d+(?:\.\d+)?)", m[3])
    return Package(fam, int(m[2]), tuple(sorted((float(b[1]), float(b[2])))) if b else None)


_STANDARD_WIDTH = {"SOIC": 3.9, "TSSOP": 4.4, "MSOP": 3.0}
_FIXED_BODY = {"SOT-23", "TSOT-23", "SOT-223", "SOT-89"}


@lru_cache
def footprint_pads(fp: str) -> tuple[str, ...]:
    lib, _, name = fp.partition(":")
    path = config.footprint_dir() / f"{lib}.pretty" / f"{name}.kicad_mod"
    if not path.exists():
        return ()
    return tuple(p[1] for p in find_all(loads(path.read_text(encoding="utf-8")), "pad") if p[1])


def package_problem(p: Part, sym: symbols.Symbol, fp: str) -> str | None:
    pads = footprint_pads(fp)
    if not pads:
        return "footprint not in the KiCad library"
    want, have = read_package(p.package), read_package(fp.partition(":")[2])
    if not want or not have:
        return f"cannot compare package {p.package!r} with {fp}"
    if want[:2] != have[:2]:
        return f"package {p.package} is not {fp}"
    if want.body and have.body:
        if max(abs(a - b) for a, b in zip(want.body, have.body)) > 0.2:
            return f"body size of {p.package} differs from {fp}"
    elif want.family not in _FIXED_BODY and not (have.body and abs(have.body[0] - _STANDARD_WIDTH.get(want.family, -9)) <= 0.1):
        return f"body size of {p.package} is not stated"
    pins = {q.number for q in sym.pins}
    if not pins <= set(pads):
        return f"symbol pins {sorted(pins - set(pads))} have no pad in {fp}"
    if set(pads) - pins:
        return f"pads {sorted(set(pads) - pins)} have no symbol pin"
    if p.joints not in (len(pads), len(set(pads)), 5):  # 5 is the catalogue's filler value
        return f"{p.joints} solder joints listed, {fp} has {len(pads)} pads"
    return None


def _ic(p: Part) -> tuple[Mapped | None, str]:
    why = "part number is not a KiCad symbol"
    for rx, lib_id in _ic_patterns(p.category).get(p.mpn[:4], []):
        if not rx.fullmatch(p.mpn):
            continue
        sym = symbols.load(lib_id)
        fp = sym.prop("Footprint")
        if ":" not in fp:
            why = f"{lib_id} has no default footprint"
            continue
        why = package_problem(p, sym, fp)
        if why is None:
            return Mapped(lib_id, fp), ""
    return None, why


# Connectors: KiCad names the footprint after the exact part, so list them one by one.
_EXACT = {
    "TYPE-C-31-M-12": Mapped("Connector:USB_C_Receptacle_USB2.0_16P", "Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12"),
    "USB4125-GF-A": Mapped("Connector:USB_C_Receptacle_PowerOnly_6P", "Connector_USB:USB_C_Receptacle_GCT_USB4125-xx-x_6P_TopMnt_Horizontal"),
    "USB4105-GF-A": Mapped("Connector:USB_C_Receptacle_USB2.0_16P", "Connector_USB:USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal"),
}


def explain(p: Part) -> tuple[Mapped | None, str]:
    if p.category in ("chip", "hardware"):
        c = CHIPS[p.params["chip"]]
        if {q.number for q in symbols.load(c.symbol).pins} != set(footprint_pads(c.footprint)):
            return None, f"{c.symbol} and {c.footprint} disagree on pins"
        return Mapped(c.symbol, c.footprint), ""
    if p.mpn in _EXACT:
        m = _EXACT[p.mpn]
        if {q.number for q in symbols.load(m.symbol).pins} != set(footprint_pads(m.footprint)):
            return None, f"{m.symbol} and {m.footprint} disagree on pins"
        return m, ""
    if p.category in IC_CATEGORIES:
        return _ic(p)
    m = _generic(p)
    return (m, "") if m else (None, f"no verified footprint for {p.category} in {p.package}")


@lru_cache(maxsize=None)
def lookup(p: Part) -> Mapped | None:
    return explain(p)[0]
