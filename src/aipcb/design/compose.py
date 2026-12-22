"""A design as blocks and connections, turned into a circuit plus a parts request."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product
from typing import Literal

from pydantic import Field, model_validator

from ..circuit import Circuit, Component, Net
from ..select.engine import Constraint, Costs, Price, Range, Request, Slot, Strict
from ..select.units import fmt
from .. import symbols
from .chips import CHIPS, Chip

GND = "GND"


class DesignError(ValueError):
    pass


class BlockSpec(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    module: str
    params: dict = {}


class Outline(Strict):
    width: float = Field(gt=5, le=400)
    height: float = Field(gt=5, le=400)


class DesignSpec(Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    boards: int = Field(gt=0)
    costs: Costs
    price: Price = Price()
    chip_price: dict[str, Range] = {}  # price of one part by chip kind: mcu, sensor, ldo, buck, connector ...
    ambient_max: float = 50
    blocks: list[BlockSpec] = Field(min_length=1)
    nets: dict[str, list[str]]  # net name -> "block.port"
    loads: dict[str, float] = {}  # extra current drawn from a net by things off this board, A
    i2c_hz: float = 100e3
    board: Outline | None = None  # chosen from the parts when left out
    sides: dict[str, Literal["left", "right", "top", "bottom"]] = {}  # block -> board edge for its connector

    @model_validator(mode="after")
    def _ids(self):
        ids = [b.id for b in self.blocks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate block id")
        for n in self.loads:
            if n not in self.nets:
                raise ValueError(f"load on unknown net {n!r}")
        for s in self.sides:
            if s not in ids:
                raise ValueError(f"side given for unknown block {s!r}")
        return self


@dataclass
class Source:
    """Power entering the board at a net."""
    vmin: float
    vmax: float
    imax: float
    what: str


@dataclass
class Assembly:
    spec: DesignSpec
    choice: dict[str, str]
    circuit: Circuit
    request: Request
    chips: dict[str, Chip]  # ref -> facts
    kinds: dict[str, str]  # ref -> catalogue category
    sources: dict[str, Source]
    pin_roles: dict[tuple[str, str], str] = field(default_factory=dict)


@dataclass
class _Part:
    block: str
    role: str
    prefix: str
    symbol: str
    footprint: str
    slot: dict
    chip: Chip | None = None
    ref: str = ""


class Block:
    """What a module uses to add parts and connections. Names are local to the block."""

    def __init__(self, comp: "Composer", spec: BlockSpec, chip: str | None):
        self.c, self.id, self.p, self.choice = comp, spec.id, dict(spec.params), chip
        self.used_params: set[str] = {"chip"}

    # -- parameters
    def param(self, name: str, default=None, lo: float | None = None, hi: float | None = None):
        self.used_params.add(name)
        v = self.p.get(name, default)
        if v is None:
            raise DesignError(f"{self.id}: parameter {name!r} is required")
        if lo is not None and not (isinstance(v, (int, float)) and lo <= v <= hi):
            raise DesignError(f"{self.id}: {name}={v!r} is outside {lo:g} to {hi:g}")
        return v

    # -- parts; each returns the part so pins can be named
    def _add(self, role, prefix, symbol, footprint, chip=None, **slot) -> _Part:
        if any(p.block == self.id and p.role == role for p in self.c.parts):
            raise DesignError(f"{self.id}: part {role!r} added twice")
        part = _Part(self.id, role, prefix, symbol, footprint, slot, chip)
        self.c.parts.append(part)
        return part

    def chip(self, key: str, role: str = "main", prefix: str = "U") -> _Part:
        c = CHIPS[key]
        part = self._add(role, prefix, c.symbol, c.footprint, c, category="hardware" if c.hardware else "chip", need=[("chip", "in", [key])])
        for p in symbols.load(c.symbol).pins:
            if p.etype == "no_connect":
                self.c.nc.append((part, p.name))
        return part

    def r(self, role: str, a: str, b: str, ohm: float, tol: str = "5%", power: str = "62.5mW", packages=("0603",)) -> _Part:
        part = self._add(role, "R", "Device:R", "", category="resistor", packages=list(packages),
                         need=[("resistance", "=", ohm), ("tolerance", "<=", tol), ("power", ">=", power)])
        self.join(a, f"{role}.1")
        self.join(b, f"{role}.2")
        return part

    def cap(self, role: str, net: str, farad: float, volt: float, other: str = GND, packages=None) -> _Part:
        """Ceramic; volt is the highest working voltage, the rating asked for is twice that."""
        packages = packages or (["0603"] if farad <= 1.01e-6 else ["0805", "1206"] if farad < 15e-6 else ["0805", "1206", "1210"])
        part = self._add(role, "C", "Device:C", "", category="mlcc", packages=packages,
                         need=[("capacitance", "=", farad), ("voltage", ">=", 2 * volt), ("dielectric", "in", ["X5R", "X7R"])])
        self.join(net, f"{role}.1")
        self.join(other, f"{role}.2")
        return part

    def tantalum(self, role: str, net: str, farad: float, volt: float, esr: tuple[float, float]) -> _Part:
        part = self._add(role, "C", "Device:C_Polarized", "", category="tantalum",
                         need=[("capacitance", "=", farad), ("voltage", ">=", 2 * volt), ("esr", ">=", esr[0]), ("esr", "<=", esr[1])])
        self.join(net, f"{role}.1")
        self.join(GND, f"{role}.2")
        return part

    def two_pin(self, role: str, prefix: str, symbol: str, category: str, a: str, b: str, need, packages=()) -> _Part:
        part = self._add(role, prefix, symbol, "", category=category, need=need, packages=list(packages))
        pins = [p.name if p.name not in ("", "~") else p.number for p in symbols.load(symbol).pins]
        self.join(a, f"{role}.{pins[0]}")
        self.join(b, f"{role}.{pins[1]}")
        return part

    # -- connections
    def net(self, name: str) -> str:
        return name if name == GND else f"{self.id}/{name}"

    def join(self, net: str, *pins: str) -> None:
        for p in pins:
            role, _, pin = p.partition(".")
            part = next((x for x in self.c.parts if x.block == self.id and x.role == role), None)
            if part is None:
                raise DesignError(f"{self.id}: no part {role!r}")
            self.c.pins[self.net(net)].append((part, pin))

    def port(self, name: str, net: str | None = None, optional: bool = False) -> None:
        self.c.ports[f"{self.id}.{name}"] = (self.net(net or name), optional)

    def nc(self, *pins: str) -> None:
        for p in pins:
            role, _, pin = p.partition(".")
            self.c.nc.append((next(x for x in self.c.parts if x.block == self.id and x.role == role), pin))

    def source(self, net: str, vmin: float, vmax: float, imax: float, what: str) -> None:
        self.c.sources[self.net(net)] = Source(vmin, vmax, imax, what)

    def role(self, part: _Part, pin: str, role: str) -> None:
        self.c.roles.append((part, pin, role))


class Composer:
    def __init__(self, spec: DesignSpec, choice: dict[str, str]):
        self.spec, self.choice = spec, choice
        self.parts: list[_Part] = []
        self.pins: dict[str, list[tuple[_Part, str]]] = defaultdict(list)
        self.ports: dict[str, tuple[str, bool]] = {}
        self.nc: list[tuple[_Part, str]] = []
        self.sources: dict[str, Source] = {}
        self.roles: list[tuple[_Part, str, str]] = []

    def run(self) -> Assembly:
        from .modules import MODULES
        for bs in self.spec.blocks:
            b = Block(self, bs, self.choice.get(bs.id))
            MODULES[bs.module].build(b)
            extra = set(bs.params) - b.used_params
            if extra:
                raise DesignError(f"{bs.id}: {bs.module} has no parameter {', '.join(sorted(extra))}")
        # Join block-local nets into the named design nets.
        final: dict[str, str] = {GND: GND}
        for name, ports in self.spec.nets.items():
            for p in ports:
                p = self._alias(p)
                if p not in self.ports:
                    known = [k.partition(".")[2] for k in self.ports if k.startswith(p.partition(".")[0] + ".")]
                    raise DesignError(f"net {name}: no port {p!r}" + (f"; that block has {', '.join(known)}" if known else ""))
                local = self.ports[p][0]
                if final.get(local, name) != name:
                    raise DesignError(f"{p} is on both {final[local]} and {name}")
                final[local] = name
        for p, (local, optional) in self.ports.items():
            if local in final:
                continue
            if not optional:
                raise DesignError(f"port {p} is not connected")
            pins = self.pins.get(local, [])
            if len({id(x) for x, _ in pins}) <= 1:  # nothing else hangs on it: leave the pin open on purpose
                self.nc += self.pins.pop(local, [])
        counts: dict[str, int] = defaultdict(int)
        for part in self.parts:
            counts[part.prefix] += 1
            part.ref = f"{part.prefix}{counts[part.prefix]}"
        nets: dict[str, list[str]] = defaultdict(list)
        for local, pins in self.pins.items():
            for part, pin in pins:
                nets[final.get(local, local.replace("/", "_").upper())].append(f"{part.ref}.{pin}")
        sources = {final.get(k, k.replace("/", "_").upper()): v for k, v in self.sources.items()}
        circuit = Circuit(
            name=self.spec.name,
            components=[Component(ref=p.ref, symbol=p.symbol, footprint=p.footprint, value=p.chip.key if p.chip else p.role, block=p.block)
                        for p in self.parts],
            nets=[Net(name=n, pins=list(dict.fromkeys(ps)), external_power=n in sources or n == GND) for n, ps in nets.items()],
            no_connects=[f"{p.ref}.{pin}" for p, pin in self.nc])
        return Assembly(self.spec, self.choice, circuit, self._request(), {p.ref: p.chip for p in self.parts if p.chip},
                        {p.ref: p.slot["category"] for p in self.parts}, sources,
                        {(p.ref, pin): r for p, pin, r in self.roles})

    def _alias(self, p: str) -> str:
        """Some pins share a pad and carry both names: PA14 means PA14/PA15."""
        block, _, pin = p.partition(".")
        same = [k for k in self.ports if k.startswith(block + ".") and pin in k.partition(".")[2].split("/")]
        return same[0] if p not in self.ports and len(same) == 1 else p

    def _request(self) -> Request:
        slots = []
        for p in self.parts:
            need = [Constraint(param=a, op=o, value=v) for a, o, v in p.slot["need"]]
            slots.append(Slot(id=f"{p.block}.{p.role}", refs=[p.ref], category=p.slot["category"], need=need, packages=p.slot.get("packages", []),
                              symbol=p.symbol if not p.chip else None, price=self.spec.chip_price.get(p.chip.kind) if p.chip else None))
        return Request(name=self.spec.name, boards=self.spec.boards, costs=self.spec.costs, price=self.spec.price, slots=slots)


def options(spec: DesignSpec) -> dict[str, list[str]]:
    """For every block that can use more than one chip, the chips allowed."""
    from .chips import CHIPS
    from .modules import MODULES
    out = {}
    for b in spec.blocks:
        m = MODULES.get(b.module)
        if not m:
            raise DesignError(f"{b.id}: unknown module {b.module!r}; known: {', '.join(MODULES)}")
        if not m.choices:
            if "chip" in b.params:
                raise DesignError(f"{b.id}: {b.module} has no chip to choose")
            continue
        want = b.params.get("chip")
        if want is not None and want not in m.choices:
            raise DesignError(f"{b.id}: {b.module} cannot use {want!r}; it can use {', '.join(m.choices)}")
        allowed = [want] if want else list(m.choices)
        if b.params.get("humidity"):
            allowed = [c for c in allowed if CHIPS[c].humidity]
            if not allowed:
                raise DesignError(f"{b.id}: {want} does not measure humidity")
        if b.module == "buck" and "vout" in b.params:  # a chip with another fixed voltage is no alternative
            allowed = [c for c in allowed if CHIPS[c].vout is None or abs(CHIPS[c].vout - b.params["vout"]) < 0.01] or allowed
        out[b.id] = allowed
    return out


def variants(spec: DesignSpec):
    opts = options(spec)
    for combo in product(*opts.values()):
        yield dict(zip(opts, combo))


def compose(spec: DesignSpec, choice: dict[str, str]) -> Assembly:
    return Composer(spec, choice).run()


E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]
E96 = [round(10 ** (i / 96), 2) for i in range(96)]


def nearest(value: float, series: list[float]) -> float:
    dec = 1.0
    while value / dec >= 10:
        dec *= 10
    while value / dec < 1:
        dec /= 10
    best = min([*series, 10.0], key=lambda s: abs(s * dec - value))
    return float(f"{best * dec:.4g}")
