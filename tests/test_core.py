"""Fast tests: file format and pin resolution."""
import pytest

from aipcb import config, symbols
from aipcb.circuit import Circuit, CircuitError, Component, Net
from aipcb.sexpr import Sym, dumps, loads

try:
    config.kicad_root()
except config.ToolMissing:
    pytest.skip("KiCad not installed", allow_module_level=True)

LDO = Component(ref="U1", symbol="Regulator_Linear:AMS1117-3.3", footprint="x:y", value="LDO")
CAP = Component(ref="C1", symbol="Device:C", footprint="x:y", value="1uF")


def make(*nets, nc=(), comps=(LDO, CAP)):
    return Circuit(name="t", components=list(comps), nets=list(nets), no_connects=list(nc))


def test_sexpr_round_trip():
    src = '(a "q\\"uo\\\\te\\n" 1.5 yes (b (c "") -3))'
    tree = loads(src)
    assert tree[1] == 'q"uo\\te\n' and not isinstance(tree[1], Sym) and isinstance(tree[3], Sym)
    assert loads(dumps(tree)) == tree
    sym = symbols.load("Connector:USB_C_Receptacle_PowerOnly_6P").node
    assert loads(dumps(sym)) == sym


@pytest.mark.parametrize("bad", ["(a", "(a))", "(a) (b)", ""])
def test_sexpr_rejects_malformed(bad):
    with pytest.raises(ValueError):
        loads(bad)


def test_derived_symbol_is_flattened():
    s = symbols.load("Regulator_Linear:AMS1117-3.3")
    assert {p.name: p.number for p in s.pins} == {"GND": "1", "VO": "2", "VI": "3"}
    assert "extends" not in dumps(s.node)
    assert s.prop("Value") == "AMS1117-3.3"


def test_name_expands_to_all_pins():
    j = Component(ref="J1", symbol="Connector:USB_C_Receptacle_PowerOnly_6P", footprint="x:y", value="")
    assert make(comps=[j]).resolve("J1.VBUS") == [("J1", "A9"), ("J1", "B9")]


@pytest.mark.parametrize("ref,msg", [
    ("U1.VIN", "no such pin"), ("U1.3", "by name"), ("U9.VI", "unknown component"), ("U1", "bad pin reference")])
def test_pins_are_never_guessed(ref, msg):
    with pytest.raises(CircuitError, match=msg):
        make().resolve(ref)


def test_netlist_conflicts_are_errors():
    a, b = Net(name="A", pins=["U1.VI", "C1.1"]), Net(name="B", pins=["U1.GND", "C1.2"])
    with pytest.raises(CircuitError, match="neither connected"):
        make(a, b).netlist()
    assert set(make(a, b, nc=["U1.VO"]).netlist()) == {"A", "B"}
    with pytest.raises(CircuitError, match="on both"):
        make(a, Net(name="B", pins=["U1.VI", "C1.2"])).netlist()
    with pytest.raises(CircuitError, match="fewer than two"):
        make(a, Net(name="B", pins=["U1.GND"])).netlist()
    with pytest.raises(CircuitError, match="on both"):
        make(a, b, nc=["U1.VI"]).netlist()
