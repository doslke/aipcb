"""What a good placement has to respect, worked out from the netlist and datasheet facts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .. import symbols
from ..design.compose import GND
from ..design.rules import Board, match_caps

# Footprints that belong on the board edge: which way they face, and how far the edge is from their origin.
EDGE: dict[str, tuple[str, float]] = {
    "USB-C-16P": ("+y", 3.65),  # front of the shell flush with the edge
    "XH-2": ("+y", 4.0),
    "ESP32-C3-WROOM-02": ("-y", 13.1),  # antenna end of the module flush with the edge
    **{f"HDR-{n}": ("-x", 2.0) for n in range(2, 7)},
}


@dataclass(frozen=True)
class Near:
    """Keep one pad close to another. Pads are (reference, pad number)."""
    a: tuple[str, str]
    b: tuple[str, str]
    limit: float
    weight: float
    why: str


@dataclass
class Intent:
    near: list[Near] = field(default_factory=list)
    edge: dict[str, tuple[str, float]] = field(default_factory=dict)
    apart: list[tuple[str, str, float]] = field(default_factory=list)  # bodies at least this far apart
    weights: dict[str, float] = field(default_factory=dict)  # net -> wire length weight
    hot: list[str] = field(default_factory=list)


def _num(b: Board, ref: str, pin: str) -> list[str]:
    return [p.number for p in symbols.load(b.circuit.component(ref).symbol).pins if p.name == pin or p.number == pin]


def _pad(b: Board, ref: str, net: str) -> tuple[str, str]:
    return next((r, n) for r, n in sorted(b.nets[net]) if r == ref)


def derive(b: Board) -> Intent:
    it = Intent()
    placed: set[str] = set()
    turn: dict[tuple[str, str], int] = defaultdict(int)

    def near(ref: str, net: str, chip: str, pin_num: str, limit: float, weight: float, why: str) -> None:
        it.near.append(Near(_pad(b, ref, net), (chip, pin_num), limit, weight, why))
        placed.add(ref)

    def ground_of(chip: str) -> str | None:
        return next((n for r, n in sorted(b.nets[GND]) if r == chip), None)

    for r, c in b.of_kind("buck"):  # the pulsed current loops first: input capacitor, inductor, bootstrap
        sw, boot, fb = b.net(r, c.sw), b.net(r, c.boot), b.net(r, c.fb)
        for l in b.on(sw, "inductor"):
            near(l, sw, r, _num(b, r, c.sw)[0], 4.0, 4, "switch node")
        for q in b.on(boot, "mlcc"):
            near(q, boot, r, _num(b, r, c.boot)[0], 3.0, 3, "bootstrap")
        if c.vref is not None:
            for q in b.on(fb, "resistor"):
                near(q, fb, r, _num(b, r, c.fb)[0], 3.5, 3, "feedback")
        hf = [q for q in b.on(b.net(r, c.vin), "mlcc") if b.val(q, "capacitance") < 1e-6 and b.across(q, b.net(r, c.vin)) == GND]
        for q in hf:
            near(q, b.net(r, c.vin), r, _num(b, r, c.vin)[0], 2.5, 5, "input loop")
    for q, chip, pin, net in match_caps(b)[0]:
        c = b.chips[chip]
        small = b.val(q, "capacitance") < 0.9e-6
        if pin == "@out" or c.kind == "buck" and pin == c.fb:  # output capacitors sit behind the inductor
            l = b.on(b.net(chip, c.sw), "inductor")[0]
            near(q, net, l, _pad(b, l, net)[1], 5.0, 2, "converter output")
            if g := ground_of(chip):
                it.near.append(Near(_pad(b, q, GND), (chip, g), 8.0, 1, "output loop"))
            continue
        nums = _num(b, chip, pin)
        n = nums[turn[chip, pin] % len(nums)]
        if small:
            turn[chip, pin] += 1
        hot_loop = c.kind == "buck" and pin == c.vin
        near(q, net, chip, n, 3.0 if small or hot_loop else 5.0, 5 if hot_loop else 4 if small else 2, "decoupling")
        if hot_loop and (g := ground_of(chip)):
            it.near.append(Near(_pad(b, q, GND), (chip, g), 3.5, 5, "input loop"))
    home = {c.ref: c.block for c in b.circuit.components}
    for r, c in b.of_kind("buck"):  # every bulk capacitor of the converter, not just the minimum asked for
        o, l = b.buck_out(r), b.on(b.net(r, c.sw), "inductor")[0]
        for q in b.on(o, "mlcc"):
            if q not in placed and home[q] == home[r] and b.val(q, "capacitance") > 4e-6:
                near(q, o, l, _pad(b, l, o)[1], 6.0, 2, "converter output")
    for r, c in b.chips.items():
        for pin in c.pin_cap:
            if net := b.net(r, pin):
                for q in b.on(net, "mlcc"):
                    near(q, net, r, _num(b, r, pin)[0], 5.0, 1.5, "control pin")
        for pin in c.need:
            net = b.net(r, pin)
            if net and net != GND and net not in b.volts:
                for q in b.on(net, "resistor"):
                    if q not in placed:
                        near(q, net, r, _num(b, r, pin)[0], 8.0, 0.8, "strap")
        if c.kind == "connector":
            if c.key == "USB-C-16P":
                for pin in ("CC1", "CC2"):
                    for q in b.on(b.net(r, pin), "resistor"):
                        near(q, b.net(r, pin), r, _num(b, r, pin)[0], 6.0, 1.5, "USB detection")
                for pin in ("D+", "D-"):
                    n = b.net(r, pin)
                    for q in b.on(n) if n else ():
                        if q in b.chips and b.chips[q].kind == "esd":
                            near(q, n, r, _num(b, r, pin)[0], 6.0, 2, "surge protection")
            for n in {b.net(r, p.name) for p in symbols.load(c.symbol).pins} & set(b.sources):
                for q in b.on(n):
                    if b.kinds[q] in ("ptc", "schottky", "tvs"):
                        near(q, n, r, _pad(b, r, n)[1], 8.0, 1.5, "power entry")
        if c.key in EDGE:
            it.edge[r] = EDGE[c.key]
    for r in b.all("led"):
        a = b.ends(r)[1]
        for q in b.on(a, "resistor") if a else ():
            near(q, a, r, _pad(b, r, a)[1], 5.0, 1, "LED resistor")
    block = {c.ref: c.block for c in b.circuit.components}
    size = {c.ref: len(symbols.load(c.symbol).pins) for c in b.circuit.components}
    for q in sorted(block):  # anything left over stays with its own block, next to a part it is wired to
        if q in placed or size[q] > 2 and b.kinds[q] != "hardware" or q in it.edge or q in EDGE:
            continue
        mates = [(size[m], m, n) for n in b.nets if n != GND and q in b.on(n) for m in b.on(n) if m != q and block[m] == block[q] and m not in b.all("led")]
        if mates:
            _, m, n = max(mates)
            near(q, n, m, _pad(b, m, n)[1], 8.0, 0.8, "same block")
    for r, c in b.chips.items():
        if c.kind in ("ldo", "buck") and b.reg_out(r) in b.volts:
            n_in, o = b.volts[b.net(r, c.vin)], b.reg_out(r)
            i = b.draw(o, average=True)
            watt = (n_in.hi - b.volts[o].lo) * i if c.kind == "ldo" else b.volts[o].hi * i * 0.14
            if watt > 0.15:
                it.hot.append(r)
        if c.kind == "mcu" and c.i_max > 0.1:
            it.hot.append(r)
    for r, c in b.chips.items():
        if c.kind == "sensor":
            it.apart += [(h, r, 10.0) for h in it.hot]
    for n, nodes in b.nets.items():
        if n == GND:
            continue  # carried by the copper pour
        pins = len({r for r, _ in nodes})
        it.weights[n] = 0.35 if n in b.volts and pins > 4 else 1.0
    for r, c in b.of_kind("buck"):
        it.weights[b.net(r, c.sw)] = 3.0
    for r, c in b.of_kind("connector"):
        for pin in ("D+", "D-"):
            if c.key == "USB-C-16P" and b.net(r, pin):
                it.weights[b.net(r, pin)] = 2.0
    return it
