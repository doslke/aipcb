"""Deliberate mistakes on good boards, and which rule has to catch each one.

Run directly for a table that also shows what KiCad's own ERC notices:
    python bench/faults.py
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable

from aipcb.circuit import Component, Net
from aipcb.design.compose import GND, DesignSpec
from aipcb.design.rules import Board, check
from aipcb.design.run import Attempt, evaluate

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
CHOICE = {
    "sensor_node": {"reg": "AP2112K-3.3", "sense": "TMP102"},
    "dc_logger": {"input": "schottky", "conv": "TPS563201", "mcu": "STM32F103C8", "temp_a": "TMP102", "temp_b": "TMP102"},
    "usb_meter": {"reg": "AP2112K-3.3", "mcu": "STM32G030F6", "sense": "SHT30"},
    "pmos": {"input": "AO3401A", "conv": "AP63203", "mcu": "STM32F103C8", "temp_a": "TMP102", "temp_b": "TMP102"},
    "gateway": {"power": "schottky", "five": "AP63205", "three": "AP2112K-3.3", "inside": "TMP102", "outside": "SHT40"},
    "ams": {"reg": "AMS1117-3.3", "mcu": "STM32G030F6", "sense": "SHT30"},
}


@lru_cache
def base(name: str) -> Attempt:
    file = {"pmos": "dc_logger", "ams": "usb_meter"}.get(name, name)
    spec = DesignSpec.model_validate_json((EXAMPLES / f"{file}.json").read_text(encoding="utf-8"))
    if name == "pmos":  # a gate-safe input for the FET variant
        spec.blocks[0].params.update(vmin=7, vmax=10)
        spec.blocks[1].params.update(vin_max=10)
    if name == "ams":
        spec.blocks[0].module, spec.blocks[0].params = "dc_in", {"vmin": 6, "vmax": 7, "i_max": 0.2}
        spec.nets["VUSB"] = ["usb.out", "reg.in"]
        spec.blocks[1].params = {"vin_max": 7}
        return evaluate(spec, CHOICE[name] | {"usb": "schottky"})
    return evaluate(spec, CHOICE[name])


def board(name: str) -> Board:
    at = base(name)
    if not at.ok:
        raise RuntimeError(f"{name} should be a good board: {at.problem} {[f.message for f in at.findings]}")
    return Board.of(at.assembly, at.circuit.model_copy(deep=True), {r: l.part for l in at.result.lines for r in l.refs})


# -- ways to break a board ---------------------------------------------------------
def by_role(b: Board, name: str, role: str) -> str:
    """Reference of a part from its block.role name."""
    return next(s.refs[0] for s in base(name).assembly.request.slots if s.id == role)


def remove(b: Board, ref: str) -> None:
    b.circuit.components = [c for c in b.circuit.components if c.ref != ref]
    for n in b.circuit.nets:
        n.pins = [p for p in n.pins if not p.startswith(ref + ".")]
    b.circuit.no_connects = [p for p in b.circuit.no_connects if not p.startswith(ref + ".")]
    for n in [n for n in b.circuit.nets if len({q for p in n.pins for q in b.circuit.resolve(p)}) < 2]:
        b.circuit.nets.remove(n)
        b.circuit.no_connects += n.pins
    for d in (b.parts, b.chips, b.kinds):
        d.pop(ref, None)


def move(b: Board, pin: str, net: str | None) -> None:
    """Disconnect a pin and put it on another net, or leave it open."""
    nodes = set(b.circuit.resolve(pin))
    for n in b.circuit.nets:
        n.pins = [p for p in n.pins if not set(b.circuit.resolve(p)) & nodes]
    b.circuit.no_connects = [p for p in b.circuit.no_connects if not set(b.circuit.resolve(p)) & nodes]
    if net is None:
        b.circuit.no_connects.append(pin)
    else:
        found = next((n for n in b.circuit.nets if n.name == net), None)
        if found is None:
            b.circuit.nets.append(Net(name=net, pins=[pin]))
        else:
            found.pins.append(pin)
    for n in [n for n in b.circuit.nets if len({q for p in n.pins for q in b.circuit.resolve(p)}) < 2]:
        b.circuit.nets.remove(n)
        b.circuit.no_connects += n.pins


def swap(b: Board, p1: str, p2: str) -> None:
    def where(p):
        return next(n for n in b.circuit.nets if any(set(b.circuit.resolve(q)) & set(b.circuit.resolve(p)) for q in n.pins))
    a, z = where(p1), where(p2)
    for n, old, new in ((a, p1, p2), (z, p2, p1)):
        k = next(i for i, q in enumerate(n.pins) if set(b.circuit.resolve(q)) & set(b.circuit.resolve(old)))
        n.pins[k] = new


def tweak(b: Board, ref: str, **params) -> None:
    b.parts[ref] = replace(b.parts[ref], params={**b.parts[ref].params, **params})


def add_resistor(b: Board, ohm: float, n1: str, n2: str) -> None:
    donor = next(r for r in b.all("resistor"))
    ref = "R90"
    b.circuit.components.append(Component(ref=ref, symbol="Device:R", footprint=b.circuit.component(donor).footprint, value=str(ohm), block="fault"))
    b.parts[ref] = replace(b.parts[donor], params={**b.parts[donor].params, "resistance": ohm})
    b.kinds[ref] = "resistor"
    for pin, net in ((f"{ref}.1", n1), (f"{ref}.2", n2)):
        next(n for n in b.circuit.nets if n.name == net).pins.append(pin)


@dataclass(frozen=True)
class Fault:
    name: str
    base: str
    rule: str
    do: Callable[[Board], None]


def _r(base_name: str, role: str, f: Callable[[Board, str], None]) -> Callable[[Board], None]:
    return lambda b: f(b, by_role(b, base_name, role))


S, D, M = "sensor_node", "dc_logger", "usb_meter"


def _src(b: Board, **kw) -> None:
    for s in b.sources.values():
        for k, v in kw.items():
            setattr(s, k, v)


FAULTS = [
    # wrong connections
    Fault("USB-C: one CC resistor missing", S, "ER30", _r(S, "usb.rcc1", remove)),
    Fault("USB-C: both CC pins share a resistor", S, "ER30", lambda b: (remove(b, by_role(b, S, "usb.rcc2")), move(b, "J1.CC2", "USB_CC1"))),
    Fault("USB-C: CC resistor 51k instead of 5.1k", S, "ER30", _r(S, "usb.rcc1", lambda b, r: tweak(b, r, resistance=51e3))),
    Fault("USB D+ and D- swapped at the processor", S, "ER24", lambda b: swap(b, "U3.IO18", "U3.IO19")),
    Fault("serial TX wired to TX", S, "ER24", lambda b: swap(b, "J2.Pin_2", "J2.Pin_3")),
    Fault("regulator enable left open", S, "ER12", lambda b: move(b, "U2.EN", None)),
    Fault("ESP32 EN pull-up missing", S, "ER12", _r(S, "mcu.ren", remove)),
    Fault("ESP32 IO8 pull-up missing (cannot be programmed)", S, "ER12", _r(S, "mcu.rio8", remove)),
    Fault("ESP32 IO9 tied low (never starts the program)", S, "ER12", _r(S, "mcu.rio9", lambda b, r: move(b, f"{r}.1", GND))),
    Fault("LED to ground on boot pin IO8", S, "ER12", _r(S, "status.r", lambda b, r: move(b, f"{r}.1", "MCU_IO8"))),
    Fault("STM32 BOOT0 left open", D, "ER12", _r(D, "mcu.rboot", remove)),
    Fault("sensor address pin left open", S, "ER12", lambda b: move(b, "U4.ADD0", None)),
    Fault("I2C pull-ups missing", S, "ER20", lambda b: (remove(b, by_role(b, S, "sense.rsda")), remove(b, by_role(b, S, "sense.rscl")))),
    Fault("I2C pull-up to ground", S, "ER20", _r(S, "sense.rsda", lambda b, r: move(b, f"{r}.1", GND))),
    Fault("I2C pull-up 470k", S, "ER20", _r(S, "sense.rsda", lambda b, r: tweak(b, r, resistance=470e3))),
    Fault("I2C pull-up 330 ohm", S, "ER20", _r(S, "sense.rsda", lambda b, r: tweak(b, r, resistance=330))),
    Fault("two sensors at one address", D, "ER21", lambda b: move(b, f"{by_role(b, D, 'temp_b.main')}.ADD0", GND)),
    Fault("I2C on STM32 pins without I2C", D, "ER25", lambda b: (move(b, "U2.PB7", None), move(b, "U2.PB4", "SDA"))),
    Fault("SDA and SCL on different I2C units", D, "ER25", lambda b: (move(b, "U2.PB7", None), move(b, "U2.PB11", "SDA"))),
    Fault("serial output on a pin without a transmitter", D, "ER25", lambda b: (move(b, "U2.PA8", "UART_TX"), move(b, "U2.PA9", None))),
    # polarity
    Fault("tantalum reversed", "ams", "ER42", _r("ams", "reg.cout", lambda b, r: swap(b, f"{r}.1", f"{r}.2"))),
    Fault("surge clamp reversed", S, "ER42", _r(S, "usb.tvs", lambda b, r: swap(b, f"{r}.K", f"{r}.A"))),
    Fault("LED reversed", S, "ER42", _r(S, "status.led", lambda b, r: swap(b, f"{r}.K", f"{r}.A"))),
    Fault("input Schottky reversed", D, "ER42", _r(D, "input.diode", lambda b, r: swap(b, f"{r}.K", f"{r}.A"))),
    Fault("reverse-protection FET turned round", "pmos", "ER33", _r("pmos", "input.fet", lambda b, r: swap(b, f"{r}.D", f"{r}.S"))),
    # capacitors
    Fault("sensor decoupling capacitor missing", M, "ER10", _r(M, "sense.cdec", remove)),
    Fault("regulator output capacitor missing", S, "ER10", _r(S, "reg.cout", remove)),
    Fault("buck input capacitor missing", D, "ER10", _r(D, "conv.cin", remove)),
    Fault("one of three STM32 100 nF capacitors missing", D, "ER10", _r(D, "mcu.c_100nF_2", remove)),
    Fault("buck output capacitors missing", D, "ER10", lambda b: (remove(b, by_role(b, D, "conv.cout1")), remove(b, by_role(b, D, "conv.cout2")))),
    Fault("ceramic where the AMS1117 needs tantalum", "ams", "ER10", _r("ams", "reg.cout", lambda b, r: b.kinds.update({r: "mlcc"}))),
    Fault("6.3 V input capacitor on a 14 V input", D, "ER03", _r(D, "conv.cin", lambda b, r: tweak(b, r, voltage=6.3))),
    Fault("16 V ceramic on a 14 V input", D, "ER03", _r(D, "conv.cin", lambda b, r: tweak(b, r, voltage=16))),
    Fault("bootstrap capacitor to ground", D, "ER09", _r(D, "conv.cboot", lambda b, r: move(b, f"{r}.2", GND))),
    Fault("buck output capacitance far too large", D, "ER09", _r(D, "conv.cout1", lambda b, r: tweak(b, r, capacitance=220e-6))),
    Fault("bootstrap capacitor 10 nF instead of 100 nF", D, "ER09", _r(D, "conv.cboot", lambda b, r: tweak(b, r, capacitance=10e-9))),
    Fault("ESP32 start-up delay capacitor missing", S, "ER11", _r(S, "mcu.cen", remove)),
    Fault("STM32 reset capacitor missing", D, "ER11", _r(D, "mcu.crst", remove)),
    Fault("no static protection on USB data", S, "ER34", _r(S, "usb.esd", remove)),
    # power
    Fault("9 V supply on a 6.5 V regulator", S, "ER01", lambda b: _src(b, vmin=8.5, vmax=9)),
    Fault("3.3 V processor fed from USB", S, "ER01", lambda b: move(b, "U3.3V3", "VUSB")),
    Fault("I2C pulled up to 5 V", S, "ER01", _r(S, "sense.rsda", lambda b, r: move(b, f"{r}.1", "VUSB"))),
    Fault("regulator overheats with an extra 300 mA", M, "ER05", lambda b: b.loads.update({"+3V3": 0.3})),
    Fault("not enough input voltage for the regulator", M, "ER06", lambda b: (_src(b, vmin=3.4, vmax=3.6), b.loads.update({"+3V3": 0.4}))),
    Fault("regulator overloaded", M, "ER07", lambda b: b.loads.update({"+3V3": 0.55})),
    Fault("USB port overloaded", S, "ER07", lambda b: b.loads.update({"VUSB": 0.4})),
    Fault("feedback resistors swapped", D, "ER01", lambda b: (lambda t, u, p: (tweak(b, t, resistance=b.val(u, "resistance")), tweak(b, u, resistance=1000.0)))(by_role(b, D, "conv.rfb_top"), by_role(b, D, "conv.rfb_bot"), 0)),
    Fault("feedback bottom resistor missing", D, "ER08", _r(D, "conv.rfb_bot", remove)),
    Fault("inductor saturates", D, "ER09", _r(D, "conv.l", lambda b, r: tweak(b, r, isat=0.6))),
    Fault("inductor 100 uH instead of 3.3 uH", D, "ER09", _r(D, "conv.l", lambda b, r: tweak(b, r, inductance=100e-6))),
    Fault("fuse too small", D, "ER33", _r(D, "input.fuse", lambda b, r: tweak(b, r, hold=0.1))),
    Fault("surge clamp conducts at the working voltage", D, "ER31", _r(D, "input.tvs", lambda b, r: tweak(b, r, vrwm=5.0))),
    Fault("no damping at the USB input", S, "ER35", _r(S, "usb.rdamp", remove)),
    Fault("damping resistor 100 ohm: too large to work", S, "ER35", _r(S, "usb.rdamp", lambda b, r: tweak(b, r, resistance=100.0))),
    Fault("damping capacitor too small", S, "ER35", _r(S, "usb.cdamp", lambda b, r: tweak(b, r, capacitance=100e-9))),
    Fault("surge clamp far above the converter's limit", "gateway", "ER36", _r("gateway", "power.tvs", lambda b, r: tweak(b, r, vclamp=45.0))),
    Fault("surge clamp missing", D, "ER31", _r(D, "input.tvs", remove)),
    Fault("no reverse-polarity protection", D, "ER32", lambda b: (lambda r: (remove(b, r), next(n for n in b.circuit.nets if n.name == "VIN").pins.extend(["F1.2"]), b.circuit.no_connects.remove("F1.2")))(by_role(b, D, "input.diode"))),
    Fault("FET gate above its limit", "pmos", "ER33", lambda b: _src(b, vmax=14)),
    # small parts
    Fault("LED without series resistor value (10 ohm)", S, "ER45", _r(S, "status.r", lambda b, r: tweak(b, r, resistance=10))),
    Fault("LED resistor 100k", S, "ER45", _r(S, "status.r", lambda b, r: tweak(b, r, resistance=100e3))),
    Fault("33 ohm bleeder across a 14 V rail", D, "ER04", lambda b: add_resistor(b, 33.0, "VIN", GND)),
    Fault("sensor powered from an unconnected net", S, "ER02", lambda b: move(b, "U4.V+", "NOWHERE") or b.circuit.nets.append(Net(name="NOWHERE", pins=["U4.V+", "U3.IO10"])) or [b.circuit.no_connects.remove(p) for p in ("U4.V+", "U3.IO10")]),
    Fault("3.3 V processor drives a 5 V sensor", M, "ER22", lambda b: move(b, f"{by_role(b, M, 'sense.main')}.VDD", "VUSB")),
]


def run(f: Fault) -> tuple[Board, list]:
    b = board(f.base)
    f.do(b)
    b.refresh()
    return b, check(b)


def _erc(f: Fault, folder: Path) -> list[str]:
    from aipcb import kicad, project, schematic
    b, _ = run(f)
    folder.mkdir(parents=True, exist_ok=True)
    clean = {n.name: n.external_power for n in base(f.base).circuit.nets}
    for n in b.circuit.nets:
        n.external_power = clean.get(n.name, False)
    sch = folder / f"{b.circuit.name}.kicad_sch"
    schematic.write(b.circuit, sch)
    project.write(b.circuit, folder)
    rep = kicad.erc(sch, folder / "erc.json")
    return sorted({v["type"] for s in rep["sheets"] for v in s["violations"]})


def main() -> int:
    from concurrent.futures import ThreadPoolExecutor
    root = Path(__file__).resolve().parent.parent / "runs" / "faults"
    for f in FAULTS:
        base(f.base)
    with ThreadPoolExecutor(6) as ex:
        erc = list(ex.map(lambda x: _erc(x[1], root / f"{x[0]:02d}"), enumerate(FAULTS)))
    ours = theirs = 0
    for f, e in zip(FAULTS, erc):
        found = {x.rule for x in run(f)[1]}
        hit = f.rule in found
        ours, theirs = ours + hit, theirs + bool(e)
        print(f"{'caught' if hit else 'MISSED'}  {f.rule}  ERC {'caught ' + ','.join(e) if e else '-'}  | {f.name}" + ("" if hit else f"  (found {sorted(found)})"))
    print(f"\nrules caught {ours} of {len(FAULTS)}; KiCad ERC reported something on {theirs}")
    return 0 if ours == len(FAULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
