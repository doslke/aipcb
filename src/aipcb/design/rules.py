"""Electrical rules that ERC cannot check.

The rules look only at the finished netlist, the parts actually chosen, the
datasheet facts and what the user said comes in. They do not trust the module
that drew the circuit.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

from .. import symbols
from ..circuit import Circuit
from ..select.catalog import Part
from ..select.units import fmt
from .chips import Chip
from .compose import GND, Assembly, Source

WORTH_AVOIDING = {"ER36"}  # warnings for which a dearer design is chosen when there is one
MARGIN = 1.3  # spare supply current asked for
TJ_MARGIN = 25.0


@dataclass
class Finding:
    rule: str
    severity: str  # error / warn
    refs: list[str]
    nets: list[str]
    message: str
    fix: str = ""


@dataclass
class V:
    """Voltage range of a net; origin says where it comes from."""
    lo: float
    hi: float
    origin: str = ""


@dataclass
class Board:
    circuit: Circuit
    parts: dict[str, Part]  # ref -> chosen part
    chips: dict[str, Chip]
    kinds: dict[str, str]
    sources: dict[str, Source]
    loads: dict[str, float]
    ambient: float
    i2c_hz: float
    pin_roles: dict[tuple[str, str], str]
    volts: dict[str, V] = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    sides: dict[str, str] = field(default_factory=dict)  # part -> board side the user asked for

    @classmethod
    def of(cls, a: Assembly, circuit: Circuit, parts: dict[str, Part]) -> "Board":
        b = cls(circuit, parts, dict(a.chips), dict(a.kinds), {n: replace(s) for n, s in a.sources.items()}, dict(a.spec.loads), a.spec.ambient_max, a.spec.i2c_hz, dict(a.pin_roles))
        for block, side in a.spec.sides.items():
            mine = [c.ref for c in circuit.components if c.block == block]
            lead = [r for r in mine if r in b.chips and b.chips[r].kind not in ("esd", "fet")] or [r for r in mine if b.kinds.get(r) == "led"] or mine
            b.sides[lead[0]] = side
        b.refresh()
        return b

    # -- graph --------------------------------------------------------------
    def refresh(self) -> None:
        self.nets = self.circuit.netlist()
        self.of_pin = {n: net for net, nodes in self.nets.items() for n in nodes}
        self.names = {(c.ref, p.number): p.name for c in self.circuit.components for p in symbols.load(c.symbol).pins}
        self.solve()

    def net(self, ref: str, pin: str) -> str | None:
        """Net of a pin given by name (or by number for unnamed pins)."""
        c = self.circuit.component(ref)
        for p in symbols.load(c.symbol).pins:
            if p.name == pin or p.number == pin:
                if (ref, p.number) in self.of_pin:
                    return self.of_pin[ref, p.number]
        return None

    def ends(self, ref: str) -> tuple[str | None, str | None]:
        """Nets of a two-pin part, pin 1 first (cathode of diodes, plus of polarised capacitors)."""
        return self.of_pin.get((ref, "1")), self.of_pin.get((ref, "2"))

    def on(self, net: str, kind: str | None = None) -> list[str]:
        return sorted({r for r, _ in self.nets.get(net, ()) if kind is None or self.kinds.get(r) == kind})

    def all(self, *kinds: str) -> list[str]:
        return [c.ref for c in self.circuit.components if self.kinds.get(c.ref) in kinds]

    def of_kind(self, kind: str) -> list[tuple[str, Chip]]:
        return [(r, c) for r, c in self.chips.items() if c.kind == kind]

    def val(self, ref: str, param: str, default=None):
        p = self.parts.get(ref)
        return default if p is None else p.params.get(param, default)

    def across(self, ref: str, net: str) -> str | None:
        a, b = self.ends(ref)
        return b if a == net else a if b == net else None

    # -- voltages -------------------------------------------------------------
    def buck_out(self, ref: str) -> str | None:
        sw = self.net(ref, self.chips[ref].sw)
        for l in self.on(sw, "inductor") if sw else []:
            return self.across(l, sw)
        return None

    def reg_out(self, ref: str) -> str | None:
        c = self.chips[ref]
        return self.buck_out(ref) if c.kind == "buck" else self.net(ref, c.vout_pin)

    def feedback(self, ref: str) -> tuple[float, float] | None:
        """Output range set by a resistor divider, over part tolerances."""
        c = self.chips[ref]
        fb, out = self.net(ref, c.fb), self.buck_out(ref)
        if fb is None or out is None:
            return None
        top = [r for r in self.on(fb, "resistor") if self.across(r, fb) == out]
        bot = [r for r in self.on(fb, "resistor") if self.across(r, fb) == GND]
        if len(top) != 1 or len(bot) != 1:
            return None
        rt, rb = self.val(top[0], "resistance"), self.val(bot[0], "resistance")
        tt, tb = self.val(top[0], "tolerance") / 100, self.val(bot[0], "tolerance") / 100
        if not rb:
            return None
        lo = c.vref * (1 - c.vref_tol) * (1 + rt * (1 - tt) / (rb * (1 + tb)))
        hi = c.vref * (1 + c.vref_tol) * (1 + rt * (1 + tt) / (rb * (1 - tb)))
        return lo, hi

    def solve(self) -> None:
        self.volts = {GND: V(0, 0, "ground")}
        self.unresolved = []
        for n, s in self.sources.items():
            self.volts[n] = V(s.vmin, s.vmax, s.what)
        for _ in range(len(self.nets) + 1):
            before = len(self.volts)
            for r in self.all("ptc", "schottky"):
                a, b = self.ends(r)  # schottky: a cathode, b anode
                drop = self.val(r, "vf", 0.6) if self.kinds[r] == "schottky" else 0.0
                pairs = [(b, a)] if self.kinds[r] == "schottky" else [(a, b), (b, a)]
                for src, dst in pairs:
                    if src in self.volts and dst not in self.volts and src != GND and dst:
                        v = self.volts[src]
                        self.volts[dst] = V(v.lo - drop, v.hi, r)
            for r, c in self.of_kind("fet"):
                d, s = self.net(r, "D"), self.net(r, "S")
                if d in self.volts and s and s not in self.volts:
                    self.volts[s] = V(self.volts[d].lo - 0.05, self.volts[d].hi, r)
            for r, c in self.chips.items():
                if c.kind not in ("ldo", "buck") or self.net(r, c.vin) not in self.volts:
                    continue
                out = self.reg_out(r)
                if out is None or out in self.volts:
                    continue
                if c.vout is not None:
                    self.volts[out] = V(c.vout * (1 - c.vout_tol), c.vout * (1 + c.vout_tol), r)
                elif fb := self.feedback(r):
                    self.volts[out] = V(*fb, r)
            if len(self.volts) == before:
                break

    def level(self, ref: str, pin: str) -> tuple[str, V | None, str]:
        """What a logic input sees at power-up: high / low / open, the rail, and through what."""
        net = self.net(ref, pin)
        if net is None:
            return "open", None, ""
        if net == GND:
            return "low", None, "ground"
        if net in self.volts:
            return "high", self.volts[net], net
        up, down, rail = 0.0, 0.0, None
        for r in self.on(net, "resistor"):
            far, ohm = self.across(r, net), max(self.val(r, "resistance"), 1e-3)
            led = next((l for l in self.on(far, "led") if far not in self.volts), None) if far else None
            if far == GND:
                down += 1 / ohm
            elif far in self.volts:
                up += 1 / ohm
                rail = self.volts[far]
            elif led and self.across(led, far) == GND:  # an LED to ground drags the pin down as well
                down += 1 / ohm
        if up and down:
            frac = up / (up + down)
            return ("high" if frac >= 0.75 else "low" if frac <= 0.25 else "between"), rail, f"divider at {frac:.0%} of the rail"
        return ("high", rail, "pull-up") if up else ("low", None, "pull-down") if down else ("open", None, "")

    # -- currents ----------------------------------------------------------------
    def draw(self, net: str, average: bool = False, _seen: frozenset = frozenset()) -> float:
        """Current taken from a net by everything downstream of it."""
        if net in _seen or net not in self.nets:
            return 0.0
        seen = _seen | {net}
        total = self.loads.get(net, 0.0)
        for r, c in self.chips.items():
            pins = [p for p in c.supply if self.net(r, p) == net]
            if pins and c.kind not in ("ldo", "buck"):
                total += c.i_avg if average and c.i_avg is not None else c.i_max
            if c.kind in ("ldo", "buck") and self.net(r, c.vin) == net and (out := self.reg_out(r)):
                i = self.draw(out, average, seen)
                if c.kind == "buck" and out in self.volts and net in self.volts and self.volts[net].lo > 0:
                    i *= self.volts[out].hi / (0.85 * self.volts[net].lo)
                total += i + c.iq
        for r in self.all("ptc", "schottky"):
            far = self.across(r, net)
            if far and self.volts.get(far) and self.volts[far].origin == r:
                total += self.draw(far, average, seen)
        for r, c in self.of_kind("fet"):
            if self.net(r, "D") == net and (s := self.net(r, "S")):
                total += self.draw(s, average, seen)
        for r in self.on(net, "resistor"):  # indicator LEDs fed straight from a rail
            far = self.across(r, net)
            if far and far not in self.volts and any(self.across(l, far) == GND for l in self.on(far, "led")):
                total += max(0.0, self.volts[net].hi - 1.8) / max(self.val(r, "resistance"), 1) if net in self.volts else 0
        return total


Rule = Callable[[Board], list[Finding]]
RULES: dict[str, tuple[str, Rule]] = {}


def rule(id: str, title: str):
    def add(f: Rule) -> Rule:
        assert id not in RULES
        RULES[id] = (title, f)
        return f
    return add


def _err(id, refs, nets, msg, fix="", severity="error") -> Finding:
    return Finding(id, severity, [r for r in refs if r], [n for n in nets if n], msg, fix)


# -- limits -------------------------------------------------------------------
@rule("ER01", "pin voltage within absolute maximum")
def abs_max(b: Board):
    out = []
    for r, c in b.chips.items():
        own = min((b.volts[n].hi for p in c.supply if (n := b.net(r, p)) in b.volts), default=None)
        for p in dict.fromkeys(q.name for q in symbols.load(b.circuit.component(r).symbol).pins):
            net = b.net(r, p)
            limit = c.abs_max.get(p)
            if limit is None and p not in c.supply and c.kind in ("mcu", "sensor"):
                limit = c.io_max if c.io_max is not None else None if c.io_max_rel is None or own is None else own + c.io_max_rel
            if net is None or limit is None:
                continue
            v = b.volts.get(net)
            if v is None:  # a signal: highest rail that can pull it up
                rails = [b.volts[f] for q in b.on(net, "resistor") if (f := b.across(q, net)) in b.volts and f != GND]
                v = max(rails, key=lambda x: x.hi, default=None)
            if v and v.hi > limit + 1e-9:
                out.append(_err("ER01", [r], [net], f"{r} pin {p} can see {v.hi:.2f} V, its limit is {limit:g} V", "use a lower rail or a part with a higher limit"))
    return out


@rule("ER02", "supply within working range")
def supply_range(b: Board):
    out = []
    for r, c in b.chips.items():
        for p, (lo, hi) in c.supply.items():
            net = b.net(r, p)
            v = b.volts.get(net)
            if net is None or v is None:
                out.append(_err("ER02", [r], [net], f"{r} supply pin {p} is not fed by any known supply", "connect it to a rail"))
            elif v.lo < lo - 1e-9 or v.hi > hi + 1e-9:
                out.append(_err("ER02", [r], [net], f"{r} pin {p} gets {v.lo:.2f} to {v.hi:.2f} V, it works from {lo:g} to {hi:g} V"))
    return out


@rule("ER03", "capacitor voltage rating")
def cap_rating(b: Board):
    out = []
    boot = {b.net(r, c.boot): c for r, c in b.of_kind("buck")}
    for r in b.all("mlcc", "tantalum"):
        a, z = b.ends(r)
        if a in boot or z in boot:
            v = 6.0  # bootstrap capacitor: gate-drive supply
        elif a in b.volts and z in b.volts:
            v = max(abs(b.volts[a].hi - b.volts[z].lo), abs(b.volts[z].hi - b.volts[a].lo))
        else:
            v = max((b.volts[f].hi for n in (a, z) if n for q in b.on(n, "resistor") if (f := b.across(q, n)) in b.volts), default=None)
        rated = b.val(r, "voltage")
        # Twice the nominal voltage is the aim; 5 % covers a rail at the top of its tolerance.
        if v is not None and rated < 2 * v * 0.95:
            hard = rated < v * (1.2 if b.kinds[r] == "mlcc" else 2)
            why = "ceramics lose much of their capacitance near the rating" if b.kinds[r] == "mlcc" else "tantalum fails short when overstressed"
            out.append(_err("ER03", [r], [a, z], f"{r} is rated {rated:g} V and sees {v:.2f} V; {why}", f"use at least {2 * v:.0f} V", "error" if hard else "warn"))
    return out


@rule("ER04", "resistor power")
def resistor_power(b: Board):
    out = []
    for r in b.all("resistor"):
        a, z = b.ends(r)
        if a in b.volts and z in b.volts:
            v = max(abs(b.volts[a].hi - b.volts[z].lo), abs(b.volts[z].hi - b.volts[a].lo))
            w, rated = v * v / max(b.val(r, "resistance"), 1e-3), b.val(r, "power")
            if w > 0.5 * rated:
                out.append(_err("ER04", [r], [a, z], f"{r} dissipates {fmt(w, 'W')}, rated {fmt(rated, 'W')}", "use a larger part or value", "error" if w > rated else "warn"))
    return out


# -- regulators ---------------------------------------------------------------
@rule("ER05", "regulator temperature")
def heat(b: Board):
    out = []
    for r, c in b.chips.items():
        vin, o = b.volts.get(b.net(r, c.vin)) if c.vin else None, None
        if c.kind not in ("ldo", "buck") or vin is None or (o := b.reg_out(r)) not in b.volts:
            continue
        i = b.draw(o, average=True)
        p = (vin.hi - b.volts[o].lo) * i + vin.hi * c.iq if c.kind == "ldo" else b.volts[o].hi * i * (1 / 0.88 - 1)
        tj, limit = b.ambient + p * c.theta_ja, c.tj_max - TJ_MARGIN
        if tj > limit:
            out.append(_err("ER05", [r], [o], f"{r} reaches {tj:.0f} C at {b.ambient:g} C ambient ({fmt(p, 'W')} x {c.theta_ja:g} C/W, average {fmt(i, 'A')}); limit used is {limit:.0f} C",
                            "lower the input voltage, use a buck converter, or a package that sheds more heat"))
    return out


@rule("ER06", "regulator dropout")
def dropout(b: Board):
    out = []
    for r, c in b.of_kind("ldo"):
        n_in, o = b.net(r, c.vin), b.reg_out(r)
        if n_in not in b.volts or o is None:
            continue
        i = b.draw(o)
        pts = ((0.0, 0.0), *c.dropout)
        for (i0, v0), (i1, v1) in zip(pts, pts[1:]):
            if i <= i1:
                break
        d = v0 + (v1 - v0) * (i - i0) / (i1 - i0)
        if len(c.dropout) == 1:
            d = v1  # only one figure is published
        head = b.volts[n_in].lo - c.vout
        if head < d * 1.05:
            out.append(_err("ER06", [r], [n_in, o], f"{r} has {head:.2f} V of headroom and needs {d:.2f} V at {fmt(i, 'A')}", "raise the input or use a lower-dropout part"))
    return out


@rule("ER07", "supply current")
def budget(b: Board):
    out = []
    for r, c in b.chips.items():
        if c.kind in ("ldo", "buck") and (o := b.reg_out(r)):
            i = b.draw(o)
            floor = max((x.i_supply_min for q, x in b.chips.items() if any(b.net(q, p) == o for p in x.supply)), default=0)
            if max(i * MARGIN, floor) > c.iout + 1e-9:
                out.append(_err("ER07", [r], [o], f"{r} supplies {fmt(c.iout, 'A')}; {o} needs {fmt(max(i * MARGIN, floor), 'A')}"
                                + (f" ({fmt(i, 'A')} plus 30 %)" if i * MARGIN >= floor else " (asked for by a part's maker)")))
    for n, s in b.sources.items():
        if (i := b.draw(n)) > s.imax + 1e-9:
            out.append(_err("ER07", [], [n], f"{s.what} gives {fmt(s.imax, 'A')}; the board can draw {fmt(i, 'A')}"))
    return out


@rule("ER08", "adjustable output voltage")
def adjustable(b: Board):
    out = []
    for r, c in b.of_kind("buck"):
        o = b.buck_out(r)
        if o is None:
            out.append(_err("ER08", [r], [b.net(r, c.sw)], f"{r} has no inductor from its switch pin to an output"))
        elif c.vref is not None and b.feedback(r) is None:
            out.append(_err("ER08", [r], [b.net(r, c.fb)], f"{r} feedback pin needs one resistor to the output and one to ground"))
        elif c.vref is None and b.net(r, c.fb) != o:
            out.append(_err("ER08", [r], [b.net(r, c.fb), o], f"{r} has a fixed output, so its feedback pin must connect to the output"))
    return out


@rule("ER09", "inductor")
def inductor(b: Board):
    out = []
    for r, c in b.of_kind("buck"):
        sw, o, n_in = b.net(r, c.sw), b.buck_out(r), b.net(r, c.vin)
        if o not in b.volts or n_in not in b.volts:
            continue
        l = b.on(sw, "inductor")[0]
        h, i, vo, vi = b.val(l, "inductance"), b.draw(o), b.volts[o].hi, b.volts[n_in].hi
        if not c.inductor[0] * 0.99 <= h <= c.inductor[1] * 1.01:
            out.append(_err("ER09", [l, r], [sw], f"{l} is {fmt(h, 'H')}; {r} is specified for {fmt(c.inductor[0], 'H')} to {fmt(c.inductor[1], 'H')}"))
        peak = i + vo * (1 - vo / vi) / (h * c.fsw) / 2
        isat, irms = b.val(l, "isat"), b.val(l, "irms")
        if isat is None or isat < 1.2 * peak:
            out.append(_err("ER09", [l], [sw], f"{l} saturates at {fmt(isat, 'A') if isat else 'an unstated current'}; the peak is {fmt(peak, 'A')}"))
        if irms < i:
            out.append(_err("ER09", [l], [sw], f"{l} is rated {fmt(irms, 'A')}, the load is {fmt(i, 'A')}"))
        boot = b.net(r, c.boot)
        caps = [q for q in b.on(boot, "mlcc") if b.across(q, boot) == sw] if boot else []
        if not caps:
            out.append(_err("ER09", [r], [boot, sw], f"{r} has no bootstrap capacitor between {c.boot} and {c.sw}"))
        elif not 47e-9 <= sum(b.val(q, "capacitance") for q in caps) <= 330e-9:
            out.append(_err("ER09", caps, [boot, sw], f"{r} bootstrap capacitor is {fmt(b.val(caps[0], 'capacitance'), 'F')}; the maker asks for 100nF"))
        total = sum(b.val(q, "capacitance") for q in b.on(o) if b.kinds.get(q) in ("mlcc", "tantalum") and b.across(q, o) == GND)
        if c.cout_max and total > c.cout_max * 1.2:
            out.append(_err("ER09", [r], [o], f"{o} carries {fmt(total, 'F')}; {r} is specified for at most {fmt(c.cout_max, 'F')} and may become unstable"))
    return out


# -- capacitors ---------------------------------------------------------------
def match_caps(b: Board) -> tuple[list[tuple[str, str, str, str]], list[tuple[float, str, str, str, str]]]:
    """Give every capacitor a maker asks for a different capacitor on that net.

    Returns (capacitor, chip, pin, net) for what was found and
    (farad, kind, chip, pin, net) for what is missing.
    """
    found, missing = [], []
    asks: dict[str, list] = defaultdict(list)
    for r, c in b.chips.items():
        for cap in c.caps:
            if net := b.buck_out(r) if cap.pin == "@out" else b.net(r, cap.pin):
                asks[net].append((cap.farad, cap.kind, r, cap.pin))
    for net, need in asks.items():
        have = [(b.val(q, "capacitance"), b.kinds[q], b.val(q, "esr"), q) for q in b.on(net) if b.kinds.get(q) in ("mlcc", "tantalum") and b.across(q, net) == GND]
        for farad, kind, r, pin in sorted(need, key=lambda x: (x[1] == "any", -x[0])):
            def fits(h):
                _, k, esr, _ = h
                return kind == "any" or (kind == "ceramic" and k == "mlcc") or (kind == "tantalum" and k == "tantalum" and esr and 0.1 <= esr <= 10)
            left, used = farad * 0.79, []
            # A small capacitor is there for fast current pulses; a large one cannot stand in for it.
            most = 10.1 * farad if farad < 0.9e-6 else math.inf
            # Among equals prefer the block the chip is in, so that parts drawn together stay together.
            home = b.circuit.component(r).block
            for h in sorted((h for h in have if fits(h) and h[0] <= most),
                            key=lambda h: (h[0] < farad * 0.79, abs(h[0] - farad), b.circuit.component(h[3]).block != home, h[3])):
                if left <= 0:
                    break
                if h[0] < farad * 0.2:
                    continue
                left -= h[0]
                used.append(h)
            if left > 0:
                missing.append((farad, kind, r, pin, net))
            else:
                for h in used:
                    have.remove(h)
                    found.append((h[3], r, pin, net))
    return found, missing


@rule("ER10", "decoupling and regulator capacitors")
def capacitors(b: Board):
    return [_err("ER10", [r], [net], f"{r} pin {pin} needs {fmt(farad, 'F')} of {'' if kind == 'any' else kind + ' '}capacitance to ground on {net}, "
                 "which is missing or already counted for another pin", f"add {fmt(farad, 'F')} next to {r}")
            for farad, kind, r, pin, net in match_caps(b)[1]]


@rule("ER11", "capacitors at reset and enable pins")
def control_caps(b: Board):
    out = []
    for r, c in b.chips.items():
        for pin, (lo, hi) in c.pin_cap.items():
            net = b.net(r, pin)
            total = sum(b.val(q, "capacitance") for q in b.on(net, "mlcc") if b.across(q, net) == GND) if net else 0
            if not lo <= total <= hi:
                out.append(_err("ER11", [r], [net], f"{r} pin {pin} has {fmt(total, 'F') if total else 'no capacitor'}; {fmt(lo, 'F')} to {fmt(hi, 'F')} is expected for a clean start"))
    return out


# -- logic ---------------------------------------------------------------------
@rule("ER12", "enable, reset and boot pins")
def straps(b: Board):
    out = []
    for r, c in b.chips.items():
        for pin, want in c.need.items():
            level, _, via = b.level(r, pin)
            ok = {"high": level == "high", "low": level == "low", "high_or_open": level in ("high", "open"),
                  "not_low": level not in ("low", "between"), "driven": level in ("high", "low")}[want]
            if not ok:
                text = {"high": "must be high", "low": "must be low", "high_or_open": "must be high or open", "not_low": "must not be pulled low", "driven": "must be tied high or low"}[want]
                out.append(_err("ER12", [r], [b.net(r, pin)], f"{r} pin {pin} {text} at power-up, it is {level}{f' ({via})' if via else ''}"))
    return out


def _bus(b: Board) -> dict[tuple[str, str], list[tuple[str, Chip]]]:
    bus = defaultdict(list)
    for r, c in b.chips.items():
        if c.i2c:
            bus[b.net(r, c.i2c[0]), b.net(r, c.i2c[1])].append((r, c))
    return bus


@rule("ER20", "I2C pull-ups")
def i2c_pullups(b: Board):
    out = []
    rise = 1000e-9 if b.i2c_hz <= 100e3 else 300e-9 if b.i2c_hz <= 400e3 else 120e-9
    for nets, devs in _bus(b).items():
        for net, name in zip(nets, ("SDA", "SCL")):
            if net is None:
                out.append(_err("ER20", [r for r, _ in devs], [], f"{name} of {devs[0][0]} is not connected"))
                continue
            ups = [q for q in b.on(net, "resistor") if (f := b.across(q, net)) in b.volts and f != GND]
            if not ups:
                out.append(_err("ER20", [r for r, _ in devs], [net], f"{net} ({name}) has no pull-up; I2C cannot work without one", "add 4.7 kohm to the supply"))
                continue
            ohm = 1 / sum(1 / b.val(q, "resistance") for q in ups)
            rail = max(b.volts[b.across(q, net)].hi for q in ups)
            cap = 20e-12 + 10e-12 * len(b.on(net))
            low, high = (rail - 0.4) / 3e-3, rise / (0.8473 * cap)
            if not low <= ohm <= high:
                out.append(_err("ER20", ups, [net], f"{net} pull-up is {fmt(ohm, 'Ω')}; at {b.i2c_hz / 1e3:g} kHz it should be {fmt(low, 'Ω')} to {fmt(high, 'Ω')}"))
    return out


@rule("ER21", "I2C addresses")
def i2c_addresses(b: Board):
    out = []
    for nets, devs in _bus(b).items():
        seen: dict[int, str] = {}
        for r, c in devs:
            level = b.level(r, c.address_pin)[0] if c.address_pin else ""
            addr = c.address.get(level)
            if addr is None:
                continue
            if addr in seen:
                out.append(_err("ER21", [seen[addr], r], list(nets), f"{seen[addr]} and {r} both answer at address 0x{addr:02X}", "change an address pin or use another bus"))
            seen.setdefault(addr, r)
    return out


@rule("ER22", "logic levels between chips")
def levels(b: Board):
    out = []
    logic = {r: v for r, c in b.chips.items() if c.kind in ("mcu", "sensor") for p in list(c.supply)[:1] if (v := b.volts.get(b.net(r, p)))}
    for net, nodes in b.nets.items():
        if net in b.volts:
            continue
        users = sorted({r for r, n in nodes if r in logic and b.names[r, n] not in b.chips[r].supply})
        for x in users:
            for y in users:
                if x == y:
                    continue
                c = b.chips[y]
                limit = c.io_max if c.io_max is not None else logic[y].hi + (c.io_max_rel or 0.3)
                if logic[x].hi > limit + 1e-9 and not (b.chips[x].i2c and net in (b.net(x, p) for p in b.chips[x].i2c)):
                    out.append(_err("ER22", [x, y], [net], f"{x} drives {net} up to {logic[x].hi:.2f} V, {y} accepts {limit:.2f} V", "power both from one rail or shift the level"))
                elif logic[x].lo < 0.7 * logic[y].hi:
                    out.append(_err("ER22", [x, y], [net], f"{x} drives {net} to only {logic[x].lo:.2f} V, {y} needs {0.7 * logic[y].hi:.2f} V for a high"))
    return out


@rule("ER24", "serial and debug pins connected the right way")
def crossing(b: Board):
    out = []
    by_net = defaultdict(list)
    for r, c in b.chips.items():
        for p, role in c.roles.items():
            if n := b.net(r, p):
                by_net[n].append((r, role))
    for (r, p), role in b.pin_roles.items():
        if n := b.net(r, p):
            by_net[n].append((r, role))
    for net, users in by_net.items():
        roles = [x for _, x in users]
        refs = [r for r, _ in users]
        for bad, why in (("uart_tx", "two transmitters are connected together"), ("uart_rx", "two receivers are connected together")):
            if roles.count(bad) > 1:
                out.append(_err("ER24", refs, [net], f"{net}: {why}", "cross TX and RX"))
        for x, y in (("usb_dp", "usb_dn"), ("swdio", "swclk")):
            if x in roles and y in roles:
                out.append(_err("ER24", refs, [net], f"{net} joins {x} and {y}"))
    for r, c in b.of_kind("connector"):
        if c.key == "USB-C-16P":
            for pin, wrong in (("D+", "usb_dn"), ("D-", "usb_dp")):
                n = b.net(r, pin)
                if n and wrong in [x for _, x in by_net.get(n, [])]:
                    out.append(_err("ER24", [r], [n], f"USB {pin} of {r} goes to a {'D-' if wrong == 'usb_dn' else 'D+'} pin", "swap the data lines"))
    return out


@rule("ER25", "processor pins that offer the function they are used for")
def pin_functions(b: Board):
    out = []
    for r, c in b.of_kind("mcu"):
        if not c.functions:
            continue
        by_net = {n: f.split() for p, f in c.functions.items() if (n := b.net(r, p))}
        here = {b.of_pin[r, q.number] for q in symbols.load(b.circuit.component(r).symbol).pins if (r, q.number) in b.of_pin}
        for sda, scl in _bus(b):
            if sda in here or scl in here:
                a = {f[:4] for f in by_net.get(sda, []) if f.startswith("I2C") and f.endswith("SDA")}
                z = {f[:4] for f in by_net.get(scl, []) if f.startswith("I2C") and f.endswith("SCL")}
                if not a & z:
                    good = sorted({f"{p} ({x})" for p, f in c.functions.items() for x in f.split() if x.startswith("I2C")})
                    out.append(_err("ER25", [r], [sda, scl], f"{r} cannot run I2C on the pins wired to {sda} and {scl}", f"use a matching pair from {', '.join(good)}"))
        for (h, pin), role in b.pin_roles.items():
            n = b.net(h, pin)
            if n in here:
                want = "_TX" if role == "uart_rx" else "_RX"  # the far end listens, so we must talk
                if not any(f.startswith("USART") and f.endswith(want) for f in by_net.get(n, [])):
                    good = [p for p, f in c.functions.items() if any(x.startswith("USART") and x.endswith(want) for x in f.split())]
                    out.append(_err("ER25", [r, h], [n], f"{r} cannot {'send' if want == '_TX' else 'receive'} serial data on the pin wired to {n}", f"use one of {', '.join(good)}"))
    return out


# -- connectors and protection --------------------------------------------------------
@rule("ER30", "USB-C configuration resistors")
def usb_cc(b: Board):
    out = []
    for r, c in b.of_kind("connector"):
        if c.key != "USB-C-16P":
            continue
        nets = [b.net(r, "CC1"), b.net(r, "CC2")]
        if nets[0] is not None and nets[0] == nets[1]:
            out.append(_err("ER30", [r], nets[:1], f"{r}: CC1 and CC2 share one resistor; some cables then supply no power", "give each its own 5.1 kohm"))
            continue
        for n, pin in zip(nets, ("CC1", "CC2")):
            down = [b.val(q, "resistance") for q in b.on(n, "resistor") if b.across(q, n) == GND] if n else []
            if len(down) != 1 or not 4590 <= down[0] <= 5610:
                out.append(_err("ER30", [r], [n], f"{r}: {pin} needs 5.1 kohm to ground, found {', '.join(fmt(x, 'Ω') for x in down) or 'nothing'}; a C-to-C cable would supply no power"))
    return out


def _behind(b: Board, net: str) -> set[str]:
    """Nets reached from an input through fuses, diodes and series FETs."""
    seen, todo = set(), [net]
    while todo:
        n = todo.pop()
        if n in seen or n == GND or n is None:
            continue
        seen.add(n)
        todo += [b.across(q, n) for q in b.on(n) if b.kinds.get(q) in ("ptc", "schottky")]
        todo += [b.net(q, p) for q, c in b.of_kind("fet") for p, o in (("S", "D"), ("D", "S")) if b.net(q, o) == n]
    return seen


@rule("ER31", "surge clamp on power inputs")
def clamp(b: Board):
    out = []
    for n, s in b.sources.items():
        path = _behind(b, n)
        tvs = [q for m in path for q in b.on(m, "tvs") if b.across(q, m) == GND]
        if not tvs:
            out.append(_err("ER31", [], [n], f"{s.what} has no surge clamp", "add a TVS diode", "warn"))
        for q in tvs:
            if b.val(q, "vrwm") < s.vmax * 0.9:
                out.append(_err("ER31", [q], [n], f"{q} starts to conduct at {b.val(q, 'vrwm'):g} V but {s.what} can be {s.vmax:g} V", "use a higher stand-off voltage"))
    return out


CABLE_L, CABLE_R = 1e-6, 0.2  # about one metre of supply cable with its contacts
BIAS = 0.6  # what a small X5R or X7R capacitor keeps at its working voltage, on the low side


@lru_cache
def plug_in_peak(volt: float, c: float, dampers: tuple[tuple[float, float], ...]) -> float:
    """Highest voltage on c when a live cable is plugged in. dampers: (farad, ohm) branches beside it."""
    dt = 2 * math.pi * math.sqrt(CABLE_L * c) / 400
    i = v = top = 0.0
    held = [0.0] * len(dampers)
    for _ in range(1600):
        flow = [(v - h) / r for h, (_, r) in zip(held, dampers)]
        i += dt * (volt - i * CABLE_R - v) / CABLE_L
        v += dt * (i - sum(flow)) / c
        held = [h + dt * f / f_ for h, f, (f_, _) in zip(held, flow, dampers)]
        top = max(top, v)
    return top


@rule("ER35", "voltage when a live cable is plugged in")
def plug_in(b: Board):
    """Cable inductance and a ceramic capacitor ring to almost twice the supply. A surge clamp conducts too late to help."""
    out = []
    for n, s in b.sources.items():
        path = _behind(b, n)
        direct, damp = 0.0, []
        for m in sorted(path):
            direct += sum(b.val(q, "capacitance") for q in b.on(m, "mlcc") if b.across(q, m) == GND)
            damp += [(b.val(q, "capacitance"), max(b.val(q, "esr") or 0.1, 0.05)) for q in b.on(m, "tantalum") if b.across(q, m) == GND]
            for r in b.on(m, "resistor"):  # a resistor in series with a capacitor to ground
                far, ohm = b.across(r, m), b.val(r, "resistance")
                if far and far != GND and far not in b.volts and 0.05 <= ohm <= 10:
                    damp += [(b.val(q, "capacitance") * BIAS, ohm) for q in b.on(far, "mlcc") if b.across(q, far) == GND]
        if not direct:
            continue
        peak = max(plug_in_peak(s.vmax, direct * k, tuple(damp)) for k in (1.0, BIAS))
        for r, c in b.chips.items():
            for pin, limit in c.abs_max.items():
                if b.net(r, pin) in path and peak > limit >= s.vmax:
                    out.append(_err("ER35", [r], [b.net(r, pin)], f"plugging in a live {s.what} cable can push {r} pin {pin} to about {peak:.1f} V, its limit is {limit:g} V "
                                    f"(1 m of cable, {fmt(direct, 'F')} of ceramic capacitor)", "add a capacitor of several times that size in series with about 1 ohm"))
    return out


@rule("ER36", "surge clamp against what it protects")
def clamp_level(b: Board):
    """A clamp rated for the supply may still let more through than the chip behind it takes.

    A warning, because the figure is for the clamp's full surge current and at 24 V no chip in the library is clear of it;
    but designs without it are preferred. USB is left out: its supply is regulated and ER35 covers plugging in.
    """
    out = []
    for n, s in b.sources.items():
        if s.what.startswith("USB"):
            continue
        path = _behind(b, n)
        clamps = [(b.val(q, "vclamp"), q) for m in path for q in b.on(m, "tvs") if b.across(q, m) == GND and b.val(q, "vclamp")]
        for v, q in sorted(clamps)[:1]:
            weak = {r: c.abs_max[p] for r, c in b.chips.items() for p in c.abs_max if b.net(r, p) in path and c.abs_max[p] < v}
            for r, limit in sorted(weak.items()):
                out.append(_err("ER36", [q, r], [n], f"in a full surge {q} lets up to {v:g} V through, {r} takes {limit:g} V", "choose a chip with a higher input rating if the supply cable is long or shared with motors or relays", "warn"))
    return out


@rule("ER34", "static protection on USB data")
def usb_esd(b: Board):
    out = []
    for r, c in b.of_kind("connector"):
        for pin in ("D+", "D-") if c.key == "USB-C-16P" else ():
            n = b.net(r, pin)
            if n and not any(b.chips[q].kind == "esd" for q in b.on(n) if q in b.chips):
                out.append(_err("ER34", [r], [n], f"USB {pin} has no static protection", "add a USBLC6-2 or similar next to the connector", "warn"))
    return out


@rule("ER32", "reverse polarity on wired inputs")
def reverse(b: Board):
    out = []
    for n, s in b.sources.items():
        if s.what.startswith("USB"):
            continue
        ok = any(b.kinds.get(q) == "schottky" and b.across(q, m) != GND for m in _behind(b, n) for q in b.on(m)) or \
            any(b.net(q, "D") in _behind(b, n) for q, _ in b.of_kind("fet"))
        if not ok:
            out.append(_err("ER32", [], [n], f"{s.what} has no protection against swapped wires", "add a series Schottky diode or P-channel FET", "warn"))
    return out


@rule("ER33", "series protection parts")
def series(b: Board):
    out = []
    for r in b.all("ptc"):
        n = next((x for x in b.ends(r) if x in b.volts and b.volts[x].origin != r), None)
        if n is None:
            continue
        far = b.across(r, n)
        i, hold = b.draw(far) if far else 0, b.val(r, "hold")
        derated = hold * (1 - 0.006 * max(0, b.ambient - 23))  # typical polymer fuse derating
        if i > derated:
            out.append(_err("ER33", [r], [n], f"{r} holds {fmt(derated, 'A')} at {b.ambient:g} C, the board can draw {fmt(i, 'A')}", "use a larger hold current"))
        if b.volts[n].hi > b.val(r, "vmax"):
            out.append(_err("ER33", [r], [n], f"{r} is rated {b.val(r, 'vmax'):g} V, the input can be {b.volts[n].hi:g} V"))
    for r in b.all("schottky"):
        k, a = b.ends(r)
        if a in b.volts and k in b.volts and a != GND:
            i = b.draw(k)
            if b.val(r, "vr") < 1.2 * b.volts[a].hi:
                out.append(_err("ER33", [r], [a], f"{r} blocks {b.val(r, 'vr'):g} V, a reversed input is {b.volts[a].hi:g} V"))
            if b.val(r, "current") < i:
                out.append(_err("ER33", [r], [a], f"{r} is rated {fmt(b.val(r, 'current'), 'A')}, the board can draw {fmt(i, 'A')}"))
    for r, c in b.of_kind("fet"):
        d, s, g = (b.net(r, p) for p in "DSG")
        src = b.volts.get(d) or b.volts.get(s)
        if not src:
            continue
        if d in b.volts and b.volts[d].origin == r or d not in b.volts:
            out.append(_err("ER33", [r], [d, s], f"{r} is the wrong way round: its body diode would conduct with reversed wires", "put the input on the drain"))
        if b.level(r, "G")[0] != "low":
            out.append(_err("ER33", [r], [g], f"{r} gate is not pulled to ground, so it never turns on"))
        if src.hi > 0.9 * c.vgs_max:
            out.append(_err("ER33", [r], [g, s], f"{r} gate can see {src.hi:g} V, its limit is {c.vgs_max:g} V", "clamp the gate with a Zener diode or use a Schottky diode"))
        if s and b.draw(s) > 0.8 * c.i_rating:
            out.append(_err("ER33", [r], [s], f"{r} carries {fmt(b.draw(s), 'A')}, rated {fmt(c.i_rating, 'A')}"))
    for r, c in b.of_kind("connector"):
        for n in {b.net(r, p.name) for p in symbols.load(c.symbol).pins} & set(b.sources):
            if b.draw(n) > c.i_rating or b.volts[n].hi > c.v_rating:
                out.append(_err("ER33", [r], [n], f"{r} is rated {c.i_rating:g} A and {c.v_rating:g} V"))
    return out


# -- orientation and indicators ------------------------------------------------------------
@rule("ER42", "polarity")
def polarity(b: Board):
    out = []
    for r in b.all("tantalum"):
        p, n = b.ends(r)
        if p == GND or (p in b.volts and n in b.volts and b.volts[p].hi < b.volts[n].hi):
            out.append(_err("ER42", [r], [p, n], f"{r} is reversed: its plus pin is on {p}", "swap its pins"))
    for r in b.all("tvs"):
        k, a = b.ends(r)
        if b.val(r, "polarity") == "Unidirectional" and k == GND and a in b.volts:
            out.append(_err("ER42", [r], [k, a], f"{r} is reversed and would short {a} to ground", "swap its pins"))
    for r in b.all("led"):
        k, a = b.ends(r)
        if a == GND:
            out.append(_err("ER42", [r], [k, a], f"{r} is reversed: its anode is on ground", "swap its pins"))
    for r in b.all("schottky"):
        k, a = b.ends(r)
        if k in b.volts and b.volts[k].origin != r and a not in b.volts and a != GND:
            out.append(_err("ER42", [r], [k, a], f"{r} is reversed: it blocks the supply from {k}", "swap its pins"))
    return out


@rule("ER45", "LED current")
def led_current(b: Board):
    out = []
    logic = {r: b.volts.get(b.net(r, next(iter(c.supply)))) for r, c in b.of_kind("mcu")}
    for r in b.all("led"):
        k, a = b.ends(r)
        if k != GND or a is None:
            continue
        res = b.on(a, "resistor")
        if not res:
            out.append(_err("ER45", [r], [a], f"{r} has no series resistor", "add one"))
            continue
        feed = b.across(res[0], a)
        v = b.volts.get(feed) or next((logic[q] for q in b.on(feed) if logic.get(q)), None) if feed else None
        if v is None:
            continue
        ohm = max(b.val(res[0], "resistance"), 1e-3)
        most, least = (v.hi - b.val(r, "vf_min", 1.8)) / ohm, (v.lo - b.val(r, "vf_max")) / ohm
        limit = min(b.val(r, "if_test", 0.02), 0.02 if feed in b.volts else 0.008)
        if most > limit:
            out.append(_err("ER45", [r, res[0]], [a], f"{r} can draw {fmt(most, 'A')}, the limit is {fmt(limit, 'A')}", "use a larger resistor"))
        elif least < 0.0002:
            out.append(_err("ER45", [r, res[0]], [a], f"{r} may stay dark: only {v.lo:.2f} V for a forward voltage up to {b.val(r, 'vf_max'):g} V", "", "warn"))
    return out


@rule("ER50", "every supply understood")
def understood(b: Board):
    """A regulator whose voltages could not be worked out has not been checked."""
    out = []
    for r, c in b.chips.items():
        if c.kind in ("ldo", "buck"):
            for n, what in ((b.net(r, c.vin), "input"), (b.reg_out(r), "output")):
                if n not in b.volts:
                    out.append(_err("ER50", [r], [n], f"cannot work out the {what} voltage of {r}, so its rules were not applied"))
    return out


def check(b: Board) -> list[Finding]:
    found = [f for _, fn in RULES.values() for f in fn(b)]
    return sorted(found, key=lambda f: (f.severity != "error", f.rule, f.refs))
