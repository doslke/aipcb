"""Turn the raw JLCPCB snapshot into typed parts, one category at a time.

Raw data: https://github.com/CDFER/jlcpcb-parts-database (from yaqwsx/jlcparts).
Prices there are US dollars.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..design.chips import CHIPS, find as find_chip
from .units import parse

def hash_chips() -> str:
    text = repr(sorted((k, c.parts, c.hardware) for k, c in CHIPS.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


DATA = Path(__file__).resolve().parents[3] / "data"
RAW, DB = DATA / "jlc.sqlite3", DATA / "catalog.sqlite3"
SCHEMA = f"3:{hash_chips()}"


@dataclass(frozen=True)
class F:
    """One parameter: source attribute, unit (None = text), which end of a range, plausible limits."""
    attr: str
    unit: str | None = None
    end: str = "hi"
    lo: float = float("-inf")
    hi: float = float("inf")
    required: bool = False


@dataclass(frozen=True)
class Category:
    subcategories: tuple[str, ...]
    fields: dict[str, F]
    generic: bool = False  # interchangeable part; a global minimum price does not apply
    where: tuple[str, str] | None = None  # attribute must contain this text


R, V, A = True, "V", "A"
CATEGORIES: dict[str, Category] = {
    "resistor": Category(("Chip Resistor - Surface Mount",), {
        "resistance": F("Resistance", "Ω", lo=0, hi=1e10, required=R), "power": F("Power(Watts)", "W", lo=1e-3, hi=50, required=R),
        "tolerance": F("Tolerance", "%", lo=0, hi=30, required=R), "vmax": F("Voltage-Supply(Max)", V), "type": F("Type")}, True),
    "mlcc": Category(("Multilayer Ceramic Capacitors MLCC - SMD/SMT",), {
        "capacitance": F("Capacitance", "F", lo=1e-14, hi=2e-3, required=R), "voltage": F("Voltage Rating", V, "lo", 2, 1e4, R),
        "dielectric": F("Temperature Coefficient", required=R), "tolerance": F("Tolerance", "%", lo=0, hi=100)}, True),
    "tantalum": Category(("Tantalum Capacitors",), {
        "capacitance": F("Capacitance", "F", lo=1e-8, hi=5e-3, required=R), "voltage": F("Voltage Rating", V, "lo", 2, 200, R),
        "esr": F("Equivalent Series Resistance(ESR)", "Ω", lo=1e-3, hi=100), "tolerance": F("Tolerance", "%")}, True),
    "inductor": Category(("Power Inductors",), {
        "inductance": F("Inductance", "H", lo=1e-9, hi=1, required=R), "isat": F("Current - Saturation(Isat)", A, "lo", 1e-3, 500),
        "irms": F("Current Rating", A, "lo", 1e-3, 500, R), "dcr": F("DC Resistance(DCR)", "Ω", lo=0, hi=1e4)}, True),
    "schottky": Category(("Schottky Diodes",), {
        "vr": F("Voltage - DC Reverse(Vr)", V, "lo", 5, 2000, R), "current": F("Current - Rectified", A, "lo", 1e-3, 500, R),
        "vf": F("Voltage - Forward(Vf@If)", V, lo=0.05, hi=5), "config": F("Diode Configuration", required=R)}, True),
    "tvs": Category(("ESD And Surge Protection (TVS/ESD)",), {
        "vrwm": F("Reverse Stand-Off Voltage (Vrwm)", V, "lo", 0.5, 2000, R), "vclamp": F("Clamping Voltage", V, lo=1, hi=3000, required=R),
        "polarity": F("Polarity", required=R), "channels": F("Number of Channels", "", lo=1, hi=64)}, True),
    "led": Category(("LED Indication - Discrete",), {
        "color": F("Illumination Color", required=R), "vf_max": F("Voltage - Forward(Vf)", V, "hi", 1, 12, R),
        "vf_min": F("Voltage - Forward(Vf)", V, "lo", 1, 12), "if_test": F("Test Current", A, lo=1e-4, hi=1),
        "config": F("Diode Configuration")}, True),
    "ldo": Category(("Voltage Regulators - Linear, Low Drop Out (LDO) Regulators", "Linear Voltage Regulators (LDO)"), {
        "vout": F("Output Voltage", V, lo=-60, hi=60), "vout_min": F("Output Voltage", V, "lo", -60, 60),
        "iout": F("Output Current", A, "lo", 1e-3, 20, R), "vin_max": F("Voltage - Supply", V, "hi", 1, 150, R),
        "dropout": F("Voltage Dropout", V, lo=1e-3, hi=5), "output": F("Output Type", required=R),
        "config": F("Output Configuration", required=R)}),
    "buck": Category(("DC-DC Converters",), {
        "vin_min": F("Voltage - Supply", V, "lo", 0.5, 100, R), "vin_max": F("Voltage - Supply", V, "hi", 1, 200, R),
        "iout": F("Output Current", A, "lo", 1e-3, 100, R), "vout_min": F("Output Voltage", V, "lo", -60, 200),
        "vout_max": F("Output Voltage", V, "hi", -60, 200), "freq": F("Frequency - Switching", "Hz", lo=1e3, hi=2e7),
        "output": F("Output Type"), "switch": F("Switch tube (built-in/external)")}, where=("Function", "Step-down")),
    "mcu": Category(("Microcontrollers (MCU/MPU/SOC)",), {
        "core": F("CPU Core", required=R), "vdd_min": F("Voltage - Supply", V, "lo", 0.7, 6, R), "vdd_max": F("Voltage - Supply", V, "hi", 1, 40, R),
        "flash": F("Program Storage Size", "B", lo=128, hi=1e9), "ram": F("RAM Size", "Byte", lo=8, hi=1e9), "io": F("Number of I/O", "", lo=1, hi=400)}),
    "usb": Category(("USB Connectors",), {
        "type": F("Connector Type", required=R), "gender": F("Gender", required=R), "contacts": F("Number of Contacts", "P", lo=2, hi=40, required=R),
        "mounting": F("Mounting Type", required=R), "current": F("Current Rating-Power", A, "lo", 0.1, 20)}),
    "crystal": Category(("Crystals",), {
        "frequency": F("Frequency", "Hz", lo=1e4, hi=4e8, required=R), "cl": F("Load Capacitance", "F", lo=1e-12, hi=1e-10, required=R),
        "esr": F("Equivalent Series Resistance(ESR)", "Ω", lo=0, hi=2e5)}, True),
    "mosfet": Category(("MOSFETs",), {
        "vds": F("Drain to Source Voltage", V, "lo", 5, 5000, R), "id": F("Current - Continuous Drain(Id)", A, "lo", 1e-3, 1000, R),
        "rdson": F("RDS(on)", "Ω", lo=1e-5, hi=1e3, required=R), "vgsth": F("Gate Threshold Voltage (Vgs(th))", V, "hi", 0.1, 12, R), "channel": F("Number", required=R)}, True),
    "ptc": Category(("Resettable Fuses",), {
        "hold": F("Hold Current", A, "lo", 1e-3, 50, R), "trip": F("Trip Current", A, "hi", 1e-3, 100, R), "vmax": F("Voltage - Max", V, "lo", 3, 1000, R)}, True),
    "temp_sensor": Category(("Temperature Sensors",), {
        "vdd_min": F("Voltage - Supply", V, "lo", 0.5, 40, R), "vdd_max": F("Voltage - Supply", V, "hi", 1, 60, R),
        "interface": F("Interface", required=R), "accuracy": F("Tolerance", "℃", lo=0, hi=10)}),
    "pin_header": Category(("Pin Headers",), {
        "rows": F("Number of Rows", "", lo=1, hi=6, required=R), "pins": F("Number of Pins", "P", lo=1, hi=200, required=R),
        "pitch": F("Pitch", "mm", lo=0.4, hi=10, required=R), "mounting": F("Mounting Type", required=R)}, True),
    "tact_switch": Category(("Tactile Switches",), {
        "length": F("Length", "mm", lo=1, hi=30, required=R), "width": F("Width", "mm", lo=1, hi=30, required=R),
        "height": F("Switch Height", "mm", lo=0.2, hi=40, required=R), "mounting": F("Mounting Type", required=R)}, True),
    # Parts whose datasheet has been read, from any catalogue section: see design/chips.py.
    "chip": Category((), {"chip": F("chip", required=R)}),
    "hardware": Category((), {"chip": F("chip", required=R)}, True),
}


@dataclass(frozen=True)
class Tier:
    qty: int
    usd: float


@dataclass(frozen=True)
class Part:
    lcsc: int
    category: str
    mpn: str
    mfr: str
    package: str
    joints: int
    lib: str  # basic / preferred / extended
    stock: int
    tiers: tuple[Tier, ...]
    min_charge: int  # fewest pieces billed when assembled
    loss: int  # extra pieces lost while loading
    fetched: int  # unix time this record was read from JLCPCB
    datasheet: str
    params: dict
    problems: tuple[str, ...] = ()

    __hash__ = object.__hash__

    @property
    def code(self) -> str:
        return f"C{self.lcsc}"

    def billed(self, need: int) -> int:
        return max(need + self.loss, self.min_charge)

    def unit_usd(self, qty: int) -> float:
        price = self.tiers[0].usd
        for t in self.tiers:
            if qty >= t.qty:
                price = t.usd
        return price


def parse_price(text: str) -> tuple[Tier, ...]:
    tiers = []
    for item in filter(None, text.split(",")):
        m = re.fullmatch(r"(\d+)-(\d*):(\d+(?:\.\d+)?)", item.strip())
        if not m or float(m[3]) <= 0:
            raise ValueError(f"bad price {text!r}")
        tiers.append(Tier(int(m[1]), float(m[3])))
    if not tiers or [t.qty for t in tiers] != sorted({t.qty for t in tiers}):
        raise ValueError(f"bad price {text!r}")
    return tuple(tiers)


def _storage(text: str | None, unit: str) -> str | None:
    """Memory sizes are written KB/MB/Byte; bring them to one unit for the parser."""
    if text and unit in ("B", "Byte"):
        t = re.sub(r"(?i)bytes?$", "B", text.strip())
        return re.sub(r"^([\d.]+)([KM]?)B$", lambda m: f"{float(m[1]) * {'': 1, 'K': 1024, 'M': 1048576}[m[2]]:.0f}{unit}", t)
    return text


def read_params(cat: Category, attrs: dict[str, str]) -> tuple[dict, list[str]]:
    params, problems = {}, []
    for name, f in cat.fields.items():
        text = attrs.get(f.attr)
        if f.unit is None:
            value = (text or "").strip().replace("NP0", "C0G") or None
        else:
            q = parse(_storage(text, f.unit), f.unit)
            value = None if q is None else getattr(q, f.end)
            if value is not None and not f.lo <= value <= f.hi:
                problems.append(f"{name}: implausible {text!r}")
                value = None
            elif q and q.cond:
                params[name + "_at"] = q.cond
        if value is not None:
            params[name] = value
        elif f.required:
            problems.append(f"{name}: {'missing' if not text else f'unreadable {text!r}'}")
    return params, problems


def build(raw: Path = RAW, out: Path = DB) -> dict[str, tuple[int, int]]:
    """Write the typed catalogue; returns {category: (rows, usable rows)}."""
    src = sqlite3.connect(f"file:{raw.as_posix()}?mode=ro", uri=True)
    by_sub = {s: n for n, c in CATEGORIES.items() for s in c.subcategories}
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    dst = sqlite3.connect(tmp)
    dst.execute("create table parts(lcsc integer, category text, ok integer, doc text, primary key(lcsc, category))")
    dst.execute("create table meta(k text primary key, v text)")
    stats = {n: [0, 0] for n in CATEGORIES}
    # (lcsc, category) is unique: a chip may also be listed in its ordinary category.
    numbers = sorted({n for c in CHIPS.values() for n, _ in c.parts})
    marks = ",".join("?" * len(by_sub))
    for r in src.execute(f"""select lcsc, subcategory, mfr, manufacturer, package, joints, library_type, preferred, stock,
                             price, attrition, fetched_at, datasheet, attributes from jlc_components
                             where category != '' and present = 1 and (subcategory in ({marks}) or mfr in ({",".join("?" * len(numbers))}))""",
                         (*by_sub, *numbers)):
        rows = [(by_sub[r[1]], None)] if r[1] in by_sub else []
        if chip := find_chip(r[2], r[3]):
            rows.append(("hardware" if chip.hardware else "chip", chip.key))
        for name, key in rows:
            _store(dst, stats, r, name, key)
    dst.execute("create index by_cat on parts(category, ok)")
    dst.executemany("insert into meta values(?,?)", [("schema", str(SCHEMA)), ("raw_mtime", str(raw.stat().st_mtime_ns)), ("built", str(int(time.time())))])
    dst.commit()
    dst.close()
    load.cache_clear()
    tmp.replace(out)
    return {k: tuple(v) for k, v in stats.items()}


def _store(dst, stats: dict, r: tuple, name: str, key: str | None) -> None:
    cat = CATEGORIES[name]
    try:
        attrs = json.loads(r[13] or "{}")
    except ValueError:
        attrs = {}
    if key:
        attrs = {"chip": key}
    if cat.where and cat.where[1].lower() not in attrs.get(cat.where[0], "").lower():
        return
    params, problems = read_params(cat, attrs)
    try:
        tiers = [(t.qty, t.usd) for t in parse_price(r[9])]
    except ValueError as e:
        tiers = []
        problems.append(str(e))
    att = json.loads(r[10] or "{}")
    lib = "basic" if r[6] == "base" else "preferred" if r[7] else "extended"
    doc = [r[2], r[3], r[4], r[5], lib, r[8], tiers, int(att.get("leastPatchNumber") or 0),
           int(att.get("lossNumber") or 0), r[11], r[12], params, problems]
    dst.execute("insert into parts values(?,?,?,?)", (r[0], name, int(not problems), json.dumps(doc, ensure_ascii=False)))
    stats[name][0] += 1
    stats[name][1] += not problems


def ensure() -> None:
    if DB.exists():
        with sqlite3.connect(DB) as c:
            meta = dict(c.execute("select k, v from meta"))
        c.close()
        if meta.get("schema") == str(SCHEMA) and (not RAW.exists() or meta.get("raw_mtime") == str(RAW.stat().st_mtime_ns)):
            return
    if not RAW.exists():
        raise FileNotFoundError(f"{RAW} is missing; download it with: aipcb fetch-parts")
    build()


@lru_cache(maxsize=32)
def load(category: str) -> tuple[Part, ...]:
    """Every usable part of a category."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}; known: {', '.join(CATEGORIES)}")
    ensure()
    c = sqlite3.connect(DB)
    rows = c.execute("select lcsc, doc from parts where category=? and ok=1 order by lcsc", (category,)).fetchall()
    c.close()
    from .mpn_check import check  # late import: that module reads the catalogue
    out = []
    for lcsc, doc in rows:
        d = json.loads(doc)
        part = Part(lcsc, category, *d[:6], tuple(Tier(*t) for t in d[6]), *d[7:12], tuple(d[12]))
        verdict = check(part)
        if verdict and verdict[1]:  # the part number itself contradicts the listed values
            continue
        out.append(part)
    return tuple(out)
