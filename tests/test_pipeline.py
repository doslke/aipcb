"""End-to-end build, plus deliberate damage that each gate has to catch."""
import json
import shutil
from pathlib import Path

import pytest

from aipcb import config, kicad
from aipcb.cli import load_design
from aipcb.pipeline import GateFailed, Run

try:
    config.kicad_root(), config.freerouting()
except config.ToolMissing:
    pytest.skip("KiCad or Freerouting not installed", allow_module_level=True)

pytestmark = pytest.mark.kicad
DESIGN = Path(__file__).parent.parent / "examples" / "usb_led.py"


def fresh(folder):
    circuit, board = load_design(DESIGN)
    return Run(circuit.model_copy(deep=True), board.model_copy(deep=True), folder)


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    run = fresh(tmp_path_factory.mktemp("good") / "中文 path")  # spaces and non-ASCII must work
    assert run.execute(), (run.dir / "report.md").read_text(encoding="utf-8")
    return run


@pytest.fixture
def damaged(good, tmp_path):
    """A private copy of the finished board, ready to be broken and re-checked."""
    shutil.copytree(good.dir, tmp_path / "b")
    run = fresh(tmp_path / "b")
    run.netlist, run.rules_hash = good.netlist, good.rules_hash
    return run


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {path.name}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_good_board_passes(good):
    assert [g.id for g in good.gates if not g.ok] == []
    assert len(good.gates) == 10
    assert good.facts["unrouted"] == 0
    assert (good.prod / "usb_led-gerber.zip").exists()


def test_schematic_is_deterministic(good, tmp_path):
    from aipcb import schematic
    schematic.write(good.circuit, tmp_path / "again.kicad_sch")
    assert (tmp_path / "again.kicad_sch").read_bytes() == good.sch.read_bytes()


def test_wrong_label_in_schematic_file(damaged):
    edit(damaged.sch, '(global_label "CC1"', '(global_label "CC2"')
    with pytest.raises(GateFailed, match="PR03"):
        damaged.check_schematic()


def test_missing_power_source_is_an_erc_error(tmp_path):
    run = fresh(tmp_path)
    next(n for n in run.circuit.nets if n.name == "VBUS").external_power = False
    assert not run.execute()
    assert not run.gates[-1].ok and run.gates[-1].id == "ERC"
    assert not run.prod.exists()


def test_switching_a_check_off_is_caught(damaged):
    pro = json.loads(damaged.pro.read_text(encoding="utf-8"))
    pro["board"]["design_settings"]["rule_severities"]["clearance"] = "ignore"
    damaged.pro.write_text(json.dumps(pro), encoding="utf-8")
    with pytest.raises(GateFailed, match="PR01-DRC"):
        damaged.check_board()
    assert any("ignored: clearance" in d for d in damaged.gates[-1].detail)


def _strip_tracks(run, net):
    from aipcb.sexpr import dumps, find, loads
    tree = loads(run.pcb.read_text(encoding="utf-8"))
    keep = [x for x in tree if not (isinstance(x, list) and x[0] == "segment" and find(x, "net")[-1] == net)]
    assert len(keep) < len(tree)
    run.pcb.write_text(dumps(keep) + "\n", encoding="utf-8")


def test_missing_track_is_caught(damaged):
    _strip_tracks(damaged, "LED_A")
    with pytest.raises(GateFailed, match="ROUTED"):
        damaged.check_board()


def test_short_circuit_is_caught(damaged):
    from aipcb.sexpr import S, Sym, dumps, loads
    tree = loads(damaged.pcb.read_text(encoding="utf-8"))
    tree.append(S("segment", S("start", 86.0, 58.175), S("end", 86.0, 59.825), S("width", 0.2),
                  S("layer", "F.Cu"), S("net", "LED_A"), S("uuid", "00000000-0000-4000-8000-000000000001")))
    damaged.pcb.write_text(dumps(tree) + "\n", encoding="utf-8")
    with pytest.raises(GateFailed, match="DRC.*(short|clearance)"):
        damaged.check_board()


def test_board_that_disagrees_with_schematic_is_caught(damaged):
    edit(damaged.pcb, '"5.1k"', '"51k"')
    with pytest.raises(GateFailed, match="PR02"):
        damaged.check_board()


def test_ground_pad_fenced_in_by_a_supply_is_wired(tmp_path):
    """The router once took the pour as already connected and left this pad on an island.

    Ground is now routed before the pour is added, so the same layout has to come out connected.
    """
    run = fresh(tmp_path)
    run.board.locked_tracks = []
    run.board.places["R1"].y, run.board.places["R2"].y = 11.3, 13.7
    ok = run.execute()
    assert next(g for g in run.gates if g.id == "ROUTED").ok
    assert ok or run.gates[-1].id == "DRC"


def test_failed_rerun_removes_old_production_files(damaged):
    assert damaged.prod.exists()
    damaged.board.places.pop("R3")
    assert not damaged.execute()
    assert not damaged.prod.exists()


def test_unknown_footprint_fails_cleanly(tmp_path):
    run = fresh(tmp_path)
    run.circuit.components[0].footprint = "Connector_USB:NoSuchPart"
    assert not run.execute()
    assert not run.prod.exists()
