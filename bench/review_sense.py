"""How many planted faults does the model review find? Costs money: about CNY 3 a run.

The faults are ones the rules do not notice, because that is the gap the review has to fill.

    python bench/review_sense.py            only show that the rules miss them (free)
    python bench/review_sense.py --live 4   ask the models, spending at most CNY 4
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from faults import GND, Net, board, by_role, move
from aipcb.circuit import Component
from aipcb.design.rules import check
from aipcb.llm.client import Client, Config
from aipcb.review import review as rv



def add_part(b, letter: str, value: float, one: str, two: str) -> str:
    """An ordinary-looking resistor or capacitor. one and two are nets, or a pin that is still open."""
    kind, field = {"R": ("resistor", "resistance"), "C": ("mlcc", "capacitance")}[letter]
    donor = min((r for r in b.all(kind)), key=lambda r: abs(b.val(r, field) / value - 1))
    ref = letter + str(1 + max(int(c.ref[1:]) for c in b.circuit.components if c.ref[0] == letter and c.ref[1:].isdigit()))
    b.circuit.components.append(Component(ref=ref, symbol=b.circuit.component(donor).symbol, footprint=b.circuit.component(donor).footprint, value=str(value), block="mcu"))
    b.parts[ref] = replace(b.parts[donor], params={**b.parts[donor].params, field: value})
    b.kinds[ref] = kind
    for pin, net in ((f"{ref}.1", one), (f"{ref}.2", two)):
        if "." in net:
            b.circuit.no_connects.remove(net)
            b.circuit.nets.append(Net(name="MCU_" + net.partition(".")[2], pins=[net, pin]))
        else:
            next(n for n in b.circuit.nets if n.name == net).pins.append(pin)
    return ref


def led_on_clock(b) -> str:
    ref = by_role(b, "sensor_node", "status.r")
    move(b, f"{ref}.1", b.net("U4", "SCL"))
    return ref


def plant(b) -> list[tuple[str, str]]:
    """The first set. The net-by-net review was written with faults like these in mind. Returns (part to name, what is wrong)."""
    dp = b.net("U3", "IO19")
    return [
        (add_part(b, "C", 100e-9, dp, GND), "100 nF from USB D+ to ground: USB cannot work"),
        (add_part(b, "C", 100e-9, b.net("U4", "SCL"), GND), "100 nF from I2C clock to ground: the edge takes about 0.5 ms"),
        (add_part(b, "R", 1e3, b.net("U4", "SDA"), b.net("U4", "SCL")), "1 k between I2C data and clock: each line drags the other low"),
        (led_on_clock(b), "status LED hangs on the I2C clock instead of its own pin: loads the bus and flickers"),
    ]


def series(b, pin: str, ohm: float) -> str:
    """Put a resistor between a pin and the rest of its net."""
    ref, _, name = pin.partition(".")
    net = next(n for n in b.circuit.nets if n.name == b.net(ref, name))
    nodes = set(b.circuit.resolve(pin))
    net.pins = [p for p in net.pins if not set(b.circuit.resolve(p)) & nodes]
    b.circuit.no_connects.append(pin)
    return add_part(b, "R", ohm, net.name, pin)


def held_out(b) -> list[tuple[str, str]]:
    """Other kinds of fault on another board, chosen after the review was finished. Do not tune the review on these."""
    alert = f"{by_role(b, 'dc_logger', 'temp_a.main')}.ALERT"
    b.circuit.no_connects.remove(alert)
    next(n for n in b.circuit.nets if n.name == "+3V3").pins.append(alert)
    debug = by_role(b, "dc_logger", "swd.conn")
    move(b, f"{debug}.Pin_1", "VIN")
    return [
        (alert.partition(".")[0], "open-drain ALERT output tied straight to 3.3 V: a short whenever it is active"),
        (series(b, "U2.PA9", 1e6), "1 M in series with the serial output: the edge takes tens of microseconds, 115200 baud fails"),
        (add_part(b, "R", 10.0, b.net("U2", "PA14"), "+3V3"), "10 ohm from the debug clock to 3.3 V: a debugger cannot pull it low"),
        (debug, "debug header supplies 14 V where the debugger expects its 3.3 V reference"),
    ]


SETS = {"first": ("sensor_node", plant), "held-out": ("dc_logger", held_out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS, default="first")
    ap.add_argument("--live", type=float, metavar="CNY")
    a = ap.parse_args()
    name, do = SETS[a.set]
    b = board(name)
    planted = do(b)
    b.refresh()
    text = rv.design_text(b)
    for ref, _ in planted:  # without the refresh the models once reviewed a board that had no faults
        assert sum(ref in {r for r, _ in nodes} for nodes in b.nets.values()) >= 2 and f"- {ref}: " in text, f"{ref} is not in the design the models see"
    noticed = [f for f in check(b) if f.severity == "error"]
    print("rules notice:", [f"{f.rule} {f.message}" for f in noticed] or "none of them")
    for ref, what in planted:
        print(f"  planted {ref}: {what}")
    if a.live is None:
        return
    folder = Path("runs/review_sense") / a.set
    folder.mkdir(parents=True, exist_ok=True)
    client = Client(Config(limit_cny=a.live, log=folder / "model_calls.jsonl"))
    r = rv.review(client, b, rv.TOPICS)
    rv.write(r, folder, "review")
    for ref, what in planted:
        hits = [i for i in r.items if ref in i.claim.refs or ref in i.claim.title + i.claim.mechanism]
        print(f"{ref}: " + ("; ".join(f"[{i.topic}] {i.status} ({i.claim.severity}) {i.claim.title}" for i in hits) or "NOT FOUND") + f"   [{what}]")
    refs = [p[0] for p in planted]
    other = [i for i in r.items if not any(x in i.claim.refs or x in i.claim.title + i.claim.mechanism for x in refs)]
    print("other findings:", [f"{i.status} ({i.claim.severity}) {i.claim.title}" for i in other] or "none")
    print("not reviewed:", r.problems or "nothing", "|", client.summary())


if __name__ == "__main__":
    main()
