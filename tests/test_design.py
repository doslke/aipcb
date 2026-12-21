"""Blocks, electrical rules and the choice between chip variants."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("ortools")
from aipcb import config
from aipcb.select import catalog

try:
    config.kicad_root()
except config.ToolMissing:
    pytest.skip("KiCad not installed", allow_module_level=True)
if not (catalog.RAW.exists() or catalog.DB.exists()):
    pytest.skip("parts snapshot not downloaded", allow_module_level=True)

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import faults
from aipcb import symbols
from aipcb.design.chips import CHIPS
from aipcb.design.compose import E24, E96, DesignError, DesignSpec, compose, nearest, options
from aipcb.design.modules import MODULES
from aipcb.design.rules import RULES, check
from aipcb.design.run import design, evaluate
from aipcb.pipeline import Run
from aipcb.select.mapping import footprint_pads

GOOD = ["sensor_node", "dc_logger", "usb_meter", "gateway", "pmos", "ams"]


def spec_of(name, **change):
    d = json.loads((ROOT / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    d.update(change)
    return d


@pytest.mark.parametrize("name", GOOD)
def test_good_boards_raise_nothing(name):
    assert [f.message for f in check(faults.board(name))] == []


@pytest.mark.parametrize("fault", faults.FAULTS, ids=lambda f: f.name)
def test_deliberate_mistake_is_caught(fault):
    assert fault.rule in {f.rule for f in faults.run(fault)[1]}


def test_faults_do_not_leak_between_boards():
    for f in faults.FAULTS:
        faults.run(f)
    for name in GOOD:
        assert check(faults.board(name)) == []


def test_every_rule_has_a_fault_that_triggers_it():
    untested = set(RULES) - {f.rule for f in faults.FAULTS}
    assert untested == {"ER50"}  # covered below


def test_unknown_regulator_output_is_reported():
    b = faults.board("dc_logger")
    faults.remove(b, faults.by_role(b, "dc_logger", "conv.l"))
    b.refresh()
    assert {"ER08", "ER50"} <= {f.rule for f in check(b)}


@pytest.mark.parametrize("chip", CHIPS.values(), ids=lambda c: c.key)
def test_chip_facts_name_real_pins(chip):
    pins = {p.name for p in symbols.load(chip.symbol).pins}
    used = {*chip.abs_max, *chip.supply, *chip.need, *chip.roles, *chip.pin_cap, *(c.pin for c in chip.caps), *(chip.i2c or ()),
            *(x for x in (chip.vin, chip.vout_pin, chip.sw, chip.boot, chip.fb, chip.address_pin) if x)} - {"@out"}
    assert used <= pins
    assert {p.number for p in symbols.load(chip.symbol).pins} == set(footprint_pads(chip.footprint))
    assert chip.source
    for pin, (lo, hi) in chip.supply.items():
        assert lo < hi <= chip.abs_max[pin]


@pytest.mark.parametrize("name", GOOD)
def test_schematic_passes_erc(name, tmp_path):
    run = Run(faults.base(name).circuit, None, tmp_path, priced=True)
    run.work.mkdir()
    run.schematic()  # raises when ERC, read-back or the check settings fail
    assert all(g.ok for g in run.gates)


def test_cheapest_passing_variant_wins(tmp_path):
    out = design(DesignSpec(**spec_of("sensor_node")), tmp_path)
    assert out.ok and out.best.choice == {"reg": "AP2112K-3.3", "sense": "TMP102"}
    by_reg = {a.choice["reg"]: {f.rule for f in a.errors} for a in out.attempts}
    assert "ER05" in by_reg["ME6211C33"] and "ER06" in by_reg["AMS1117-3.3"]
    assert min(a.cost for a in out.attempts) < out.best.cost  # the cheapest of all was rejected
    assert "ER05" in (tmp_path / "design.md").read_text(encoding="utf-8")


def test_no_valid_variant_leaves_no_schematic(tmp_path):
    (tmp_path / "sensor_node.kicad_sch").write_text("old")
    out = design(DesignSpec(**spec_of("sensor_node", ambient_max=100)), tmp_path)
    assert not out.ok and not (tmp_path / "sensor_node.kicad_sch").exists()
    assert "NO VALID DESIGN" in (tmp_path / "design.md").read_text(encoding="utf-8")


def test_five_volt_buck():
    d = spec_of("dc_logger")
    d["blocks"] = [b for b in d["blocks"] if b["id"] in ("input", "conv", "power")]
    d["blocks"][1]["params"].update(vout=5.0, chip="AP63205")
    d["blocks"][2]["params"].update(v=5.0)
    d["nets"] = {"VIN": ["input.out", "conv.in"], "+5V": ["conv.out", "power.a"]}
    d["loads"] = {"+5V": 0.6}
    at = evaluate(DesignSpec(**d), {"input": "schottky", "conv": "AP63205"})
    assert at.ok and not at.findings


@pytest.mark.parametrize("edit,msg", [
    (lambda d: d["blocks"][1].update(module="ldoo"), "unknown module"),
    (lambda d: d["blocks"][1].update(params={"chip": "LM7805"}), "cannot use"),
    (lambda d: d["blocks"][0]["params"].update(i_maks=1), "no parameter i_maks"),
    (lambda d: d["blocks"][0]["params"].update(i_max=9), "outside"),
    (lambda d: d["nets"].update(LED=["mcu.IO99", "status.a"]), "no port"),
    (lambda d: d["nets"].pop("VUSB"), "not connected"),
    (lambda d: d["nets"].update(X=["mcu.IO6"]), "is on both"),
    (lambda d: d["blocks"].append({"id": "usb", "module": "led"}), "duplicate block"),
    (lambda d: d.update(loads={"nope": 1}), "unknown net")])
def test_bad_designs_are_refused(edit, msg):
    d = spec_of("sensor_node")
    edit(d)
    with pytest.raises(ValueError, match=msg):
        s = DesignSpec(**d)
        compose(s, {k: v[0] for k, v in options(s).items()})


def test_every_module_is_exercised():
    used = {b["module"] for n in ("sensor_node", "dc_logger", "usb_meter") for b in spec_of(n)["blocks"]}
    assert used == set(MODULES)


def test_nearest():
    assert [nearest(v, E24) for v in (4750, 1000, 960, 98000)] == [4700, 1000, 1000, 100000]
    assert nearest(33_200, E96) == 33_200
