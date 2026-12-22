"""The verified building blocks. Every value comes from a formula or from chips.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .. import symbols
from ..select.units import fmt
from .chips import CHIPS, of_kind
from .compose import E24, E96, GND, Block, DesignError, nearest


@dataclass(frozen=True)
class Module:
    build: Callable[[Block], None]
    about: str
    choices: tuple[str, ...] = field(default=())


def _damper(b: Block, farad: float, volt: float) -> None:
    """Stops the supply from ringing when a live cable is plugged in: the surge clamp alone lets it go too high."""
    b.r("rdamp", "out", "damp", 1.0, power="100mW")
    b.cap("cdamp", "damp", farad, volt)


def usb_c_sink(b: Block) -> None:
    """USB-C as a 5 V supply, optionally with USB 2.0 data."""
    i = b.param("i_max", 0.5, 0.05, 3.0)
    data = b.param("data", False)
    b.chip("USB-C-16P", "conn", "J")
    b.join("vbus", "conn.VBUS")
    b.join(GND, "conn.GND", "conn.SHIELD")
    b.join("cc1", "conn.CC1")
    b.join("cc2", "conn.CC2")
    b.r("rcc1", "cc1", GND, 5100, "1%")  # one per pin: sharing one breaks detection with e-marked cables
    b.r("rcc2", "cc2", GND, 5100, "1%")
    b.nc("conn.SBU1", "conn.SBU2")
    b.source("vbus", 4.5, 5.5, 3.0 if i > 1.5 else 1.5 if i > 0.5 else 0.5, "USB-C VBUS")
    b.two_pin("fuse", "F", "Device:Fuse", "ptc", "vbus", "out", [("hold", ">=", round(i * 1.3, 3)), ("vmax", ">=", 6), ("trip", "<=", round(i * 5, 3))])
    b.two_pin("tvs", "D", "Device:D_Zener", "tvs", "out", GND, [("vrwm", ">=", 5), ("vrwm", "<=", 6), ("polarity", "in", ["Unidirectional"])])
    _damper(b, 10e-6, 5.5)  # USB allows 10 uF on VBUS; at 5 V this and the input capacitor keep about 7 uF between them
    b.port("out")
    if data:
        b.chip("USBLC6-2", "esd")
        b.join("dp", "conn.D+", "esd.I/O1")
        b.join("dn", "conn.D-", "esd.I/O2")
        b.join("vbus", "esd.VBUS")
        b.join(GND, "esd.GND")
        b.port("dp")
        b.port("dn")
    else:
        b.nc("conn.D+", "conn.D-")


def dc_in(b: Block) -> None:
    """Two-pin DC input with fuse, surge clamp and reverse-polarity protection."""
    vmin, vmax = b.param("vmin", None, 3, 24), b.param("vmax", None, 3, 24)
    i = b.param("i_max", 1.0, 0.05, 2.5)
    if vmin > vmax:
        raise DesignError(f"{b.id}: vmin is above vmax")
    b.chip("XH-2", "conn", "J")
    b.join("raw", "conn.Pin_1")
    b.join(GND, "conn.Pin_2")
    b.source("raw", vmin, vmax, i, "DC input")
    b.two_pin("fuse", "F", "Device:Fuse", "ptc", "raw", "fused", [("hold", ">=", round(i * 1.3, 3)), ("vmax", ">=", vmax), ("trip", "<=", round(i * 5, 3))])
    if b.choice == "AO3401A":
        # Input on the drain: the body diode conducts first, then the gate pulled to ground turns the FET on.
        b.chip("AO3401A", "fet", "Q")
        b.join("fused", "fet.D")
        b.join("out", "fet.S")
        b.join("gate", "fet.G")
        b.r("rg", "gate", GND, 100e3)
    else:
        b.two_pin("diode", "D", "Device:D_Schottky", "schottky", "out", "fused", [("vr", ">=", 1.5 * vmax), ("current", ">=", round(1.5 * i, 3)), ("vf", "<=", 0.6)])
    b.two_pin("tvs", "D", "Device:D_Zener", "tvs", "out", GND, [("vrwm", ">=", vmax), ("vrwm", "<=", round(vmax * 1.3 + 1, 2)), ("polarity", "in", ["Unidirectional"])],
              ["SMA(DO-214AC)", "DO-214AC(SMA)", "SMA", "SMB(DO-214AA)", "DO-214AA(SMB)", "SMB"])
    _damper(b, 10e-6, vmax)
    b.port("out")


def ldo(b: Block) -> None:
    """Linear regulator, fixed 3.3 V."""
    c = CHIPS[b.choice]
    vin = b.param("vin_max", 5.5, 3, 24)
    b.chip(c.key)
    b.join("in", f"main.{c.vin}")
    b.join("out", f"main.{c.vout_pin}")
    gnd = next(p.name for p in symbols.load(c.symbol).pins if p.name in ("GND", "V_{SS}"))
    b.join(GND, f"main.{gnd}")
    for pin in c.need:  # always enabled
        b.join("in", f"main.{pin}")
    for k, cap in enumerate(c.caps):
        net, volt = ("in", vin) if cap.pin == c.vin else ("out", c.vout)
        if cap.kind == "tantalum":
            b.tantalum(f"c{net}", net, cap.farad, volt, (0.3, 5.0))
        else:
            b.cap(f"c{net}", net, cap.farad, volt)
    b.port("in")
    b.port("out")


def buck(b: Block) -> None:
    """Step-down converter."""
    c = CHIPS[b.choice]
    vout = b.param("vout", None, 1.0, 6.5)
    vin_max = b.param("vin_max", None, 4, 32)
    i = b.param("i_max", 1.0, 0.05, 3.0)
    if c.vout is not None and abs(c.vout - vout) > 0.01:
        raise DesignError(f"{b.id}: {c.key} gives {c.vout} V, not {vout} V")
    b.chip(c.key)
    b.join("in", f"main.{c.vin}")
    b.join(GND, "main.GND")
    b.join("sw", f"main.{c.sw}")
    b.join("boot", f"main.{c.boot}")
    b.join("in", "main.EN")
    b.cap("cin", "in", 10e-6, vin_max, packages=["0805", "1206", "1210"])
    b.cap("cin_hf", "in", 100e-9, vin_max)
    b.cap("cboot", "boot", 100e-9, 6, other="sw")
    # Ripple about 40 % of full load, kept inside the range the maker lists.
    want = vout * (1 - vout / vin_max) / (0.4 * c.iout * c.fsw)
    choices = [x for x in (2.2e-6, 3.3e-6, 4.7e-6, 6.8e-6) if c.inductor[0] * 0.999 <= x <= c.inductor[1] * 1.001]
    henry = min(choices, key=lambda x: abs(x - want))
    ripple = vout * (1 - vout / vin_max) / (henry * c.fsw)
    b.two_pin("l", "L", "Device:L", "inductor", "sw", "out", [("inductance", "=", henry), ("isat", ">=", round(1.3 * (i + ripple / 2), 3)), ("irms", ">=", round(1.2 * i, 3))])
    b.cap("cout1", "out", 22e-6, vout)
    b.cap("cout2", "out", 22e-6, vout)
    if c.vref is None:
        b.join("out", f"main.{c.fb}")
    else:
        bottom = 10e3
        want = bottom * (vout / c.vref - 1)
        common = nearest(want, E24)  # E24 values are mostly fee-free basic parts
        b.r("rfb_top", "out", "fb", common if abs(common / want - 1) < 0.01 else nearest(want, E96), "1%")
        b.r("rfb_bot", "fb", GND, bottom, "1%")
        b.join("fb", f"main.{c.fb}")
    b.port("in")
    b.port("out")


def _gpio(b: Block, chip: str, taken: set[str]) -> None:
    for name in dict.fromkeys(p.name for p in symbols.load(CHIPS[chip].symbol).pins if p.etype == "bidirectional"):
        if name not in taken:
            b.join(name, f"main.{name}")
            b.port(name, optional=True)


def stm32_min(b: Block) -> None:
    """STM32 with decoupling, reset and boot straps, running from its internal oscillator."""
    c = CHIPS[b.choice]
    b.chip(c.key)
    b.join(GND, "main.VSS")
    b.join("vdd", *(f"main.{p}" for p in c.supply))
    if "VDDA" in c.supply:
        b.join(GND, "main.VSSA")
    seen: dict[str, int] = {}
    for cap in c.caps:
        tag = fmt(cap.farad, "F").replace(".", "u").replace("u7uF", "u7")
        seen[tag] = seen.get(tag, 0) + 1
        b.cap(f"c_{tag}_{seen[tag]}", "vdd", cap.farad, 3.6)
    b.join("nrst", "main.NRST")
    b.cap("crst", "nrst", 100e-9, 3.6)
    if "BOOT0" in c.need:
        b.join("boot0", "main.BOOT0")
        b.r("rboot", "boot0", GND, 10e3)
    b.port("vdd")
    b.port("nrst", optional=True)
    _gpio(b, c.key, set())


def esp32c3(b: Block) -> None:
    """ESP32-C3 module with the boot straps, reset delay and boot button its maker shows."""
    c = CHIPS["ESP32-C3-WROOM-02"]
    b.chip(c.key)
    b.join("vdd", "main.3V3")
    b.join(GND, "main.GND")
    b.cap("cbulk", "vdd", 10e-6, 3.6, packages=["0805"])
    b.cap("chf", "vdd", 100e-9, 3.6)
    b.join("en", "main.EN")
    b.r("ren", "vdd", "en", 10e3)
    b.cap("cen", "en", 1e-6, 3.6)
    for pin in ("IO2", "IO8", "IO9"):
        b.join(pin, f"main.{pin}")
        b.r(f"r{pin.lower()}", "vdd", pin, 10e3)
        b.port(pin, optional=True)
    if b.param("buttons", True):
        for role, net in (("sw_boot", "IO9"), ("sw_reset", "en")):
            b.chip("TS-1187A", role, "SW")
            b.join(net, f"{role}.1")
            b.join(GND, f"{role}.2")
    b.port("vdd")
    b.port("en", optional=True)
    _gpio(b, c.key, {"IO2", "IO8", "IO9"})


def i2c_sensor(b: Block) -> None:
    """Temperature or humidity sensor on I2C."""
    c = CHIPS[b.choice]
    b.chip(c.key)
    gnd = [n for n in ("VSS", "GND") if any(p.name == n for p in symbols.load(c.symbol).pins)]
    supply = next(iter(c.supply))
    b.join("vdd", f"main.{supply}")
    b.join(GND, *(f"main.{n}" for n in gnd))
    b.cap("cdec", "vdd", c.caps[0].farad, next(iter(c.supply.values()))[1])
    b.join("sda", f"main.{c.i2c[0]}")
    b.join("scl", f"main.{c.i2c[1]}")
    b.param("humidity", False)  # narrows the chips in compose.options
    level = b.param("address", "low")
    if level not in ("low", "high"):
        raise DesignError(f"{b.id}: address must be low or high")
    if c.address_pin:
        b.join(GND if level == "low" else "vdd", f"main.{c.address_pin}")
    elif level == "high":
        raise DesignError(f"{b.id}: {c.key} has one fixed address")
    if "R" in c.need:
        b.join(GND, "main.R")
    b.nc(*(f"main.{n}" for n in ("ALERT", "~{RESET}") if any(p.name == n for p in symbols.load(c.symbol).pins)))
    if b.param("pullups", True):
        ohm = b.param("pullup_ohm", 4700, 1000, 20000)
        b.r("rsda", "vdd", "sda", ohm)
        b.r("rscl", "vdd", "scl", ohm)
    for p in ("vdd", "sda", "scl"):
        b.port(p)


def led(b: Block) -> None:
    """Indicator between a logic output (or a rail) and ground."""
    v, ma = b.param("v", 3.3, 1.8, 24), b.param("ma", 2.0, 0.3, 20)
    color = b.param("color", "Red")
    vf = {"Red": 2.0, "Yellow": 2.0, "Green": 2.8, "Blue": 2.9, "White": 2.9}.get(color)
    if vf is None:
        raise DesignError(f"{b.id}: unknown LED colour {color!r}")
    if v - vf < 0.3:
        raise DesignError(f"{b.id}: {v} V is too little for a {color} LED")
    ohm = nearest((v - vf) / (ma / 1000), E24)
    watt = (v - vf) ** 2 / ohm
    b.r("r", "a", "led", ohm, "5%", "62.5mW" if watt < 0.03 else "250mW", ("0603",) if watt < 0.03 else ("1206",))
    b.two_pin("led", "D", "Device:LED", "led", GND, "led", [("color", "in", [color]), ("vf_max", "<=", round(min(v - 0.2, vf + 0.7), 2))], ["0603"])
    b.port("a")


def button(b: Block) -> None:
    """Push button to ground with pull-up and debounce capacitor."""
    b.chip("TS-1187A", "sw", "SW")
    b.join("out", "sw.1")
    b.join(GND, "sw.2")
    b.r("rup", "vdd", "out", 10e3)
    b.cap("cdeb", "out", 100e-9, 3.6)
    b.port("vdd")
    b.port("out")


def header(b: Block) -> None:
    """Pin header. pins lists the signal on each pin and must include GND, which is connected for you."""
    names = b.param("pins")
    if not isinstance(names, list) or not 2 <= len(names) <= 6 or len(set(n for n in names if n != GND)) != len([n for n in names if n != GND]):
        raise DesignError(f"{b.id}: pins must list 2 to 6 different names")
    if GND not in names:
        raise DesignError(f"{b.id}: no GND pin; whatever is plugged in needs a common ground, so add \"GND\" to pins")
    part = b.chip(f"HDR-{len(names)}", "conn", "J")
    roles = b.param("roles", {})
    for k, n in enumerate(names, 1):
        b.join(n, f"conn.Pin_{k}")
        if n != GND:
            b.port(n)
        if n in roles:
            b.role(part, f"Pin_{k}", roles[n])


MODULES: dict[str, Module] = {
    "usb_c_sink": Module(usb_c_sink, "USB-C 5 V input"),
    "dc_in": Module(dc_in, "DC input, protected", ("schottky", "AO3401A")),
    "ldo": Module(ldo, "3.3 V linear regulator", tuple(of_kind("ldo"))),
    "buck": Module(buck, "step-down converter", tuple(of_kind("buck"))),
    "stm32_min": Module(stm32_min, "STM32 minimum system", ("STM32G030F6", "STM32F103C8")),
    "esp32c3": Module(esp32c3, "ESP32-C3 Wi-Fi module"),
    "i2c_sensor": Module(i2c_sensor, "I2C temperature/humidity sensor", tuple(of_kind("sensor"))),
    "led": Module(led, "indicator LED"),
    "button": Module(button, "push button"),
    "header": Module(header, "pin header"),
}
