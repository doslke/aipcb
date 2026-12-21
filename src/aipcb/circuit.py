"""Circuit IR. Nets name pins (``U1.VI``); numbers come from the symbol library."""
from __future__ import annotations

from pydantic import BaseModel, Field

from . import symbols


class CircuitError(ValueError):
    pass


class Component(BaseModel):
    ref: str
    symbol: str
    footprint: str
    value: str
    attrs: dict[str, str] = Field(default_factory=dict)
    block: str = ""  # functional group, used to arrange the drawing


class Net(BaseModel):
    name: str
    pins: list[str]
    cls: str = "Default"
    external_power: bool = False  # driven from outside through a connector


class Circuit(BaseModel):
    name: str
    components: list[Component]
    nets: list[Net]
    no_connects: list[str] = Field(default_factory=list)

    def component(self, ref: str) -> Component:
        for c in self.components:
            if c.ref == ref:
                return c
        raise CircuitError(f"unknown component {ref!r}")

    def resolve(self, pin_ref: str) -> list[tuple[str, str]]:
        """``U1.GND`` -> every pin of that name. Never guesses."""
        ref, dot, pin = pin_ref.partition(".")
        if not dot or not pin:
            raise CircuitError(f"bad pin reference {pin_ref!r}")
        pins = symbols.load(self.component(ref).symbol).pins
        hits = [p for p in pins if p.name == pin and p.name not in ("", "~")]
        if not hits:
            by_number = [p for p in pins if p.number == pin]
            named = [p.name for p in by_number if p.name not in ("", "~")]
            if named:
                raise CircuitError(f"{pin_ref}: refer to this pin by name, {ref}.{named[0]}")
            hits = by_number
        if not hits:
            known = sorted({p.name or p.number for p in pins})
            raise CircuitError(f"{pin_ref}: no such pin; {ref} has {', '.join(known)}")
        return [(ref, p.number) for p in hits]

    def netlist(self) -> dict[str, frozenset[tuple[str, str]]]:
        """Net name -> {(ref, pin number)}; raises on any conflict or omission."""
        refs = [c.ref for c in self.components]
        if len(set(refs)) != len(refs):
            raise CircuitError("duplicate reference designators")
        if len({n.name for n in self.nets}) != len(self.nets):
            raise CircuitError("duplicate net names")
        owner: dict[tuple[str, str], str] = {}

        def claim(pin_ref: str, net: str) -> list[tuple[str, str]]:
            nodes = self.resolve(pin_ref)
            for n in nodes:
                if owner.setdefault(n, net) != net:
                    raise CircuitError(f"{n[0]}.{n[1]} is on both {owner[n]} and {net}")
            return nodes

        out = {n.name: frozenset(x for p in n.pins for x in claim(p, n.name)) for n in self.nets}
        for p in self.no_connects:
            claim(p, "<no connect>")
        for name, nodes in out.items():
            if len(nodes) < 2:
                raise CircuitError(f"net {name} has fewer than two pins")
        loose = [f"{c.ref}.{p.name or p.number}" for c in self.components
                 for p in symbols.load(c.symbol).pins if (c.ref, p.number) not in owner]
        if loose:
            raise CircuitError(f"pins neither connected nor marked no-connect: {', '.join(loose)}")
        return out
