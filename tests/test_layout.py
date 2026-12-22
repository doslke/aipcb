"""Placement, the local router and the layout rules, with damage each rule has to notice."""
import copy
import json
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("ortools")
from aipcb import config
from aipcb.select import catalog

try:
    config.kicad_root(), config.freerouting()
except config.ToolMissing:
    pytest.skip("KiCad or Freerouting not installed", allow_module_level=True)
if not (catalog.RAW.exists() or catalog.DB.exists()):
    pytest.skip("parts snapshot not downloaded", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))
import faults
from shapely.geometry import LineString, Point, Polygon

from aipcb import kicad
from aipcb.layout import geometry, intent, rules, tune
from aipcb.layout.place import Problem, board_size, place
from aipcb.layout.router import Router, bridges, stitching
from aipcb.layout.run import classes, electrical, escapes, finish, layout


def problem(name, size=None):
    b = faults.board(name)
    it = intent.derive(b)
    fps = {c.ref: c.footprint for c in b.circuit.components}
    w, h = size or board_size(fps, it.edge)
    return b, Problem(w, h, fps, {n: sorted(v) for n, v in b.nets.items() if n != "GND"}, it)


# -- geometry and placement ---------------------------------------------------------
def test_rotation_matches_kicad():
    assert [geometry.turn(1, 0, r) for r in (0, 90, 180, 270)] == [(1, 0), (0, -1), (-1, 0), (0, 1)]


def test_outline_covers_every_pad():
    for name in {c.footprint for n in ("sensor_node", "dc_logger", "usb_meter") for c in faults.base(n).circuit.components}:
        fp = geometry.load(name)
        for p in fp.pads:
            assert fp.box[0] <= p.x - p.w / 2 + 0.01 and p.x + p.w / 2 - 0.01 <= fp.box[2], name
            assert fp.box[1] <= p.y - p.h / 2 + 0.01 and p.y + p.h / 2 - 0.01 <= fp.box[3], name


@pytest.mark.parametrize("name", ["dc_logger", "sensor_node"])
def test_placement_is_clear_repeatable_and_respects_edges(name):
    b, pr = problem(name)
    a = next(p for p in (place(pr, k, 15000) for k in range(8)) if p.clear)  # a short run does not always end clear
    assert place(pr, a.seed, 15000).spots == a.spots
    rects = {r: [(x0 + s.x, y0 + s.y, x1 + s.x, y1 + s.y) for x0, y0, x1, y1 in (geometry.turn_rect(q, s.rot) for q in geometry.load(pr.footprints[r]).body)]
             for r, s in a.spots.items()}
    names = list(rects)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            for u in rects[p]:
                for v in rects[q]:
                    assert min(u[2], v[2]) - max(u[0], v[0]) <= 1e-6 or min(u[3], v[3]) - max(u[1], v[1]) <= 1e-6, (p, q)
    for r, (_, dist) in pr.intent.edge.items():
        s = a.spots[r]
        assert min(abs(d - dist) for d in (s.x, s.y, pr.width - s.x, pr.height - s.y)) < 0.06


def test_user_can_fix_the_side():
    b, pr = problem("dc_logger")
    pr.sides = {"J1": "left"}
    assert all(place(pr, s, 4000).spots["J1"].side == "left" for s in range(3))


def test_impossible_board_is_not_called_clear():
    _, pr = problem("dc_logger", (22, 16))
    assert not place(pr, 0, 4000).clear


# -- router ---------------------------------------------------------------------------
def pad(net, x, y, layers=("F.Cu",), size=0.6):
    h = size / 2
    return {"ref": f"P{x}_{y}", "num": "1", "net": net, "layers": list(layers), "x": x, "y": y, "poly": [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]], "hole": 0}


def bare(*pads, tracks=(), keepouts=()):
    return {"pads": list(pads), "tracks": list(tracks), "vias": [], "fills": {"F.Cu": [], "B.Cu": []}, "keepouts": list(keepouts)}


def wall(x, y0, y1, layer="F.Cu"):
    return {"net": "W", "layer": layer, "a": [x, y0], "b": [x, y1], "w": 0.3, "locked": False}


def clearance(route, dump, net):
    """Smallest gap between new copper and copper of other nets."""
    best = 9.0
    for t in route.tracks:
        me = LineString([t["a"], t["b"]]).buffer(t["w"] / 2)
        best = min([best] + [me.distance(Polygon(p["poly"])) for p in dump["pads"] if p["net"] != net and t["layer"] in p["layers"]]
                   + [me.distance(LineString([o["a"], o["b"]]).buffer(o["w"] / 2)) for o in dump["tracks"] if o["net"] != net and o["layer"] == t["layer"]])
    for v in route.vias:
        me = Point(v["x"], v["y"]).buffer(v["d"] / 2)
        best = min([best] + [me.distance(Polygon(p["poly"])) for p in dump["pads"] if p["net"] != net] + [me.distance(LineString([o["a"], o["b"]]).buffer(o["w"] / 2)) for o in dump["tracks"] if o["net"] != net])
    return best


def test_router_goes_straight_when_free():
    d = bare(pad("A", 2, 5), pad("A", 18, 5))
    r = Router(d, 20, 10).route("A", d["pads"][:1], d["pads"][1:], 0.2)
    assert r.length == pytest.approx(16) and not r.vias


def test_router_walks_round_a_wall_and_keeps_clearance():
    d = bare(pad("A", 2, 5), pad("A", 18, 5), pad("B", 10, 8.0), tracks=[wall(10, 0, 7)])
    r = Router(d, 20, 12).route("A", d["pads"][:1], d["pads"][1:2], 0.25, via_cost=1e6)
    assert r and not r.vias and r.length > 16 and clearance(r, d, "A") >= 0.15 - 1e-6


def test_router_uses_vias_under_a_closed_wall():
    d = bare(pad("A", 2, 5), pad("A", 18, 5), tracks=[wall(10, 0, 10)])
    r = Router(d, 20, 10).route("A", d["pads"][:1], d["pads"][1:], 0.25)
    assert len(r.vias) == 2 and clearance(r, d, "A") >= 0.15 - 1e-6


def test_router_admits_defeat():
    d = bare(pad("A", 2, 5), pad("A", 18, 5), tracks=[wall(10, 0, 10), wall(10, 0, 10, "B.Cu")])
    assert Router(d, 20, 10).route("A", d["pads"][:1], d["pads"][1:], 0.25) is None


def test_router_respects_keepouts_and_avoid_areas():
    zone = [[8, -1], [12, -1], [12, 7], [8, 7]]
    d = bare(pad("A", 2, 5), pad("A", 18, 5), keepouts=[{"layers": ["F.Cu", "B.Cu"], "poly": zone}])
    r = Router(d, 20, 12).route("A", d["pads"][:1], d["pads"][1:], 0.2)
    assert all(LineString([t["a"], t["b"]]).distance(Polygon(zone)) >= 0.1 - 1e-6 for t in r.tracks)
    r = Router(bare(*d["pads"]), 20, 12).route("A", d["pads"][:1], d["pads"][1:], 0.2, avoid=[(8, 3, 12, 12)])
    assert all(t["a"][1] < 3 or not 8 < t["a"][0] < 12 for t in r.tracks) and r.length > 16


@pytest.mark.parametrize("width", [0.2, 0.3, 0.5])
def test_diagonals_keep_clear_of_corners(width):
    # Corners at many offsets from the grid, so that some fall between two grid points.
    for k in range(12):
        o = k * 0.017
        block = [[5 + o, 0], [9, 0], [9, 5 + o / 2], [5 + o, 5 + o / 2]]
        d = bare(pad("A", 4, 2), pad("A", 7, 7), {"ref": "Z", "num": "1", "net": "B", "layers": ["F.Cu"], "x": 7, "y": 2, "poly": block, "hole": 0})
        r = Router(d, 12, 12).route("A", d["pads"][:1], d["pads"][1:2], width, via_cost=1e6)
        assert clearance(r, d, "A") >= 0.15 - 1e-6
        d = bare(*d["pads"][:2], keepouts=[{"layers": ["F.Cu"], "poly": block}])
        r = Router(d, 12, 12).route("A", d["pads"][:1], d["pads"][1:2], width, via_cost=1e6)
        assert all(LineString([t["a"], t["b"]]).distance(Polygon(block)) >= width / 2 - 1e-6 for t in r.tracks)


def test_pads_beside_a_no_copper_area_get_a_way_out():
    p = pad("A", 5.7, 5, size=0.3)
    zone = {"layers": ["F.Cu"], "poly": [[4.25, 4.25], [5.55, 4.25], [5.55, 5.75], [4.25, 5.75]]}
    ops = escapes(bare(p, pad("B", 9, 5), keepouts=[zone]))
    assert [o["net"] for o in ops] == ["A"] and ops[0]["b"][0] > 5.55 and ops[0]["locked"]
    assert LineString([ops[0]["a"], ops[0]["b"]]).buffer(ops[0]["w"] / 2).distance(Polygon(zone["poly"])) >= 0
    assert not escapes(bare(p, keepouts=[dict(zone, layers=["B.Cu"])]))


def test_no_board_is_reported_when_parts_cannot_fit(tmp_path):
    at = copy.deepcopy(faults.base("usb_meter"))
    from aipcb.design.compose import Outline
    at.assembly.spec.board = Outline(width=18, height=12)
    (tmp_path / "production").mkdir()
    out = layout(at, tmp_path, seeds=4, routed=2, rounds=1)
    assert not out.ok and finish(at, out, tmp_path) is None
    assert not (tmp_path / "production").exists()




def joined(route, pads):
    """Whether tracks and vias alone connect all pads, layer by layer."""
    todo = [(t["layer"], tuple(t["a"]), tuple(t["b"])) for t in route.tracks]
    vias = {(v["x"], v["y"]) for v in route.vias}
    seen = {(l, (float(pads[0]["x"]), float(pads[0]["y"]))) for l in pads[0]["layers"]}
    grown = True
    while grown:
        grown = False
        for l, a, b in todo:
            for q in list(seen):
                hit = q[0] == l and LineString([a, b]).distance(Point(q[1])) < 1e-6
                if hit and not {(l, a), (l, b)} <= seen:
                    seen |= {(l, a), (l, b)}
                    grown = True
        for v in vias:
            on = [l for l in ("F.Cu", "B.Cu") if (l, v) in seen or any(t[0] == l and LineString(t[1:]).distance(Point(v)) < 1e-6 and (l, t[1]) in seen for t in todo)]
            if len(on) == 1:
                seen |= {("F.Cu", v), ("B.Cu", v)}
                grown = True
    return all(any((l, (float(p["x"]), float(p["y"]))) in seen for l in p["layers"]) for p in pads)


@pytest.mark.parametrize("back", [0.5, 1.0, 3.0])
def test_a_point_on_the_way_does_not_replace_a_via(back):
    # The model's first real proposal failed here: a way point was treated as copper on both layers.
    d = bare(pad("A", 2, 5), pad("A", 18, 5), tracks=[wall(6, 0, 10), wall(14, 0, 10, "B.Cu")])
    r = tune.connect(Router(d, 20, 10), "A", 0.2, points=[(10, 7)], back_cost=back)
    assert r and joined(r, d["pads"]) and any(LineString([t["a"], t["b"]]).distance(Point(10, 7)) < 0.06 for t in r.tracks)


@pytest.mark.parametrize("way", [(10, 9), (4, 9), (17, 1), (10, 5)])
def test_a_point_on_the_way_leaves_no_dead_end(way):
    d = bare(pad("A", 2, 5), pad("A", 18, 5), pad("A", 18, 8))
    r = tune.connect(Router(d, 20, 10), "A", 0.2, points=[way])
    assert joined(r, d["pads"])
    for t in r.tracks:
        for e in (t["a"], t["b"]):
            q = Point(e)
            assert any(Polygon(p["poly"]).contains(q) for p in d["pads"]) or any(o is not t and LineString([o["a"], o["b"]]).distance(q) < 1e-6 for o in r.tracks), (e, r.tracks)


def test_cut_off_ground_is_joined_again():
    rect = lambda x0, y0, x1, y1: {"net": "GND", "outer": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "holes": []}
    d = bare(pad("GND", 3, 5), pad("GND", 15, 5))
    d["fills"] = {"F.Cu": [rect(1, 1, 6, 9), rect(8, 1, 19, 9)], "B.Cu": [rect(1, 1, 19, 9)]}
    ops = bridges(d, 20, 10)  # neither front piece reaches the back yet
    assert len(ops) == 2 and {o["op"] for o in ops} == {"via"} and sorted(o["x"] > 7 for o in ops) == [False, True]
    d["vias"] = [{k: v for k, v in o.items() if k != "op"} for o in ops]
    assert bridges(d, 20, 10) == []


# -- a real board, then damage --------------------------------------------------------------
@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("board")
    at = faults.base("dc_logger")
    out = layout(at, folder, seeds=16, routed=5, rounds=2)
    assert out.best, [c.problem for c in out.candidates]
    run = finish(at, out, folder)
    assert out.ok, out.gate_error
    b = electrical(at)
    classes(b)
    return b, kicad.worker("dump", {"pcb": str(run.pcb)}, run.work), out.best.size, run


def view(made, change=lambda d: None):
    b, d, (w, h), _ = made
    d = copy.deepcopy(d)
    change(d)
    return rules.Layout(b, d, w, h)


def found(made, change):
    return {f.rule for f in rules.check(view(made, change))}


def test_finished_board(made):
    b, d, size, run = made
    assert [g.id for g in run.gates if not g.ok] == []
    assert {"PR03", "ERC", "ROUTED", "DRC", "PR02", "PR04"} <= {g.id for g in run.gates}
    assert not [f for f in rules.check(view(made)) if f.severity == "error"]
    assert (run.prod / "dc_logger-gerber.zip").exists()
    assert sum(v["net"] == "GND" for v in d["vias"]) > 10


def shift(ref, dx, dy):
    def f(d):
        for p in d["pads"]:
            if p["ref"] == ref:
                p["x"] += dx
                p["y"] += dy
                p["poly"] = [[x + dx, y + dy] for x, y in p["poly"]]
    return f


def role(name):
    return faults.by_role(None, "dc_logger", name)


def test_far_decoupling_capacitor(made):
    b, d, (w, h), _ = made
    chip = next(p for p in d["pads"] if p["ref"] == role("mcu.main"))
    c = role("mcu.c_100nF_1")
    at = next(p for p in d["pads"] if p["ref"] == c)
    far = (w - 2 if chip["x"] < w / 2 else 2) - at["x"]
    assert "LR01" in found(made, shift(c, far, 0))


def test_far_input_capacitor(made):
    def f(d):
        for r in ("conv.cin", "conv.cin_hf"):
            shift(role(r), 0, 11)(d)
    assert {"LR01", "LR11"} <= found(made, f)


def test_connector_in_the_middle(made):
    b, d, (w, h), _ = made
    j = role("input.conn")
    p = next(p for p in d["pads"] if p["ref"] == j)
    assert "LR03" in found(made, shift(j, w / 2 - p["x"], h / 2 - p["y"]))


def test_narrow_supply_track(made):
    def f(d):
        next(t for t in d["tracks"] if t["net"] == "+3V3")["w"] = 0.02
    assert "LR10" in found(made, f)


def test_copper_under_an_antenna(made):
    assert "LR04" in found(made, lambda d: d["keepouts"].append({"layers": ["F.Cu"], "poly": [[5, 5], [9, 5], [9, 9], [5, 9]]}))


def test_sensor_beside_a_heat_source(made):
    b = made[0]
    old, b.ambient = b.ambient, b.ambient
    b.loads["+3V3"] = 0.9  # enough heat in the converter to matter
    try:
        assert intent.derive(b).apart
        _, d, _, _ = made
        s, c = role("temp_a.main"), role("conv.main")
        p, q = (next(p for p in d["pads"] if p["ref"] == r) for r in (s, c))
        assert "LR05" in found(made, shift(s, q["x"] + 3 - p["x"], q["y"] - p["y"]))
    finally:
        b.loads["+3V3"] = 0.3


def test_no_part_of_the_pour_is_left_out(made):
    """Every sizeable free area on the back carries ground, islands included."""
    from shapely.geometry import box
    import shapely
    _, d, (w, h), _ = made
    l = view(made)
    used = shapely.union_all([LineString([t["a"], t["b"]]).buffer(t["w"] / 2 + 0.6) for t in d["tracks"] if t["layer"] == "B.Cu"]
                             + [Polygon(p["poly"]).buffer(0.8) for p in d["pads"] if "B.Cu" in p["layers"]] + [Point(v["x"], v["y"]).buffer(1) for v in d["vias"]])
    bare_area = box(1, 1, w - 1, h - 1).difference(used).difference(l.ground["B.Cu"]).buffer(-1.0)
    assert bare_area.area < 1.0


def test_feedback_beside_the_switch_node(made):
    b = made[0]
    fb = b.net(role("conv.main"), "VFB")

    def f(d):
        sw = next(t for t in d["tracks"] if t["net"] == b.net(role("conv.main"), "SW"))
        d["tracks"].append({"net": fb, "layer": sw["layer"], "a": sw["a"], "b": sw["b"], "w": 0.2, "locked": False})
    assert "LR12" not in found(made, lambda d: None) and "LR12" in found(made, f)


def usb_view(change=lambda t: None):
    """The USB board with made-up data tracks over a full ground plane."""
    b = faults.board("sensor_node")
    full = [{"net": "GND", "outer": [[0, 0], [60, 0], [60, 40], [0, 40]], "holes": []}]
    d = {"pads": [], "vias": [], "keepouts": [], "fills": {"F.Cu": full, "B.Cu": copy.deepcopy(full)},
         "tracks": [{"net": n, "layer": "F.Cu", "a": [5, y], "b": [25, y], "w": 0.2, "locked": False} for n, y in (("USB_DP", 10), ("USB_DN", 11))]}
    change(d)
    for c in b.circuit.components:  # pads far apart, enough for the other rules to run
        for k, n in enumerate({num for (r, num) in b.of_pin if r == c.ref}):
            d["pads"].append(pad(b.of_pin[c.ref, n], 1 + k % 3, 1) | {"ref": c.ref, "num": n})
    return {f.rule for f in rules.check(rules.Layout(b, d, 60, 40)) if set(f.nets) & {"USB_DP", "USB_DN"}}


def test_usb_over_a_gap_in_the_ground():
    assert usb_view() == set()
    assert "LR13" in usb_view(lambda d: d["fills"].update({"B.Cu": []}))


def test_overlong_usb_lines():
    def f(d):
        d["tracks"] += [{"net": "USB_DP", "layer": "F.Cu", "a": [5, 20 + k], "b": [55, 20 + k], "w": 0.2, "locked": False} for k in range(3)]
    assert "LR14" in usb_view(f)


def test_missing_ground_plane_raises_the_score(made):
    good, bad = view(made), view(made, lambda d: d["fills"].update({"B.Cu": []}))
    assert rules.score(bad, [])["no_ground_mm"] > rules.score(good, [])["no_ground_mm"]


def test_track_width_formula():
    assert rules.width_for(1.0) == pytest.approx(0.30, abs=0.03)  # IPC-2221, 10 C rise, 1 oz outer layer
    assert rules.width_for(0) == 0


def test_stitching_keeps_clear(made):
    _, d, (w, h), _ = made
    for v in stitching(dict(d, vias=[]), w, h):
        q = Point(v["x"], v["y"])
        assert all(q.distance(Polygon(p["poly"])) >= 0.4 - 1e-6 for p in d["pads"])
        assert all(q.distance(LineString([t["a"], t["b"]])) >= 0.3 + t["w"] / 2 for t in d["tracks"] if t["net"] != "GND")


@pytest.fixture
def bench(made, tmp_path):
    import shutil
    b, _, (w, h), run = made
    shutil.copytree(run.pcb.parent, tmp_path / "b")
    (tmp_path / "b" / "work" / "build.result.json").write_text(json.dumps(run.built), encoding="utf-8")
    return tune.open_bench(b, tmp_path / "b", "dc_logger", w, h)


def test_a_moved_part_lands_in_a_free_place(bench):
    """The centre asked for is inside other parts; the program finds the nearest place that is not."""
    ref = next(c.ref for c in bench.b.circuit.components if c.footprint.startswith("Resistor_SMD:R_0603"))
    big = max(bench.b.chips, key=lambda r: sum((q[2] - q[0]) * (q[3] - q[1]) for q in bench.outline(r)))
    x0, y0, x1, y1 = bench.outline(big)[0]
    assert bench.settle(ref, (x0 + x1) / 2, (y0 + y1) / 2, 0, reach=0.3) is None
    spot = bench.settle(ref, x0, (y0 + y1) / 2, 0, reach=8)
    mine = bench.outline(ref, *spot, 0)
    others = [r for c in bench.b.circuit.components if c.ref != ref for r in bench.outline(c.ref)]
    assert not any(a < g and e < c and b < h and f < d for a, b, c, d in mine for e, f, g, h in others)


def test_moves_leave_a_legal_board_or_none(bench):
    """Turn small parts round. Whatever is kept passes every gate, whatever is not leaves the board as it was."""
    small = [c.ref for c in bench.b.circuit.components if c.footprint.startswith(("Resistor_SMD:R_0603", "Capacitor_SMD:C_0603"))][:4]
    legal = 0
    for ref in small:
        q = bench.outline(ref)[0]
        before = bench.state.rank
        ops, why = bench.relocate(ref, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2, (bench.state.dump["parts"][ref]["rot"] + 180) % 360)
        kept = bench.attempt("model", ref, ops, why)
        legal += bench.steps[-1].after is not None
        assert (bench.state.rank < before) == kept
    assert legal >= 2, "\n".join(f"{s.what}: {s.note}" for s in bench.steps)
    bench.measure()
