"""Write a .kicad_sch from a Circuit. Output is deterministic."""
from __future__ import annotations

import math
import uuid
from pathlib import Path

from . import symbols
from .circuit import Circuit, Component
from .sexpr import S, Sym, dumps, find, find_all

COLS, PITCH_X, PITCH_Y = 4, 63.5, 50.8
ORIGIN = (44.45, 44.45)
STUB = 2.54
_NS = uuid.UUID("5d0a7d0e-6a3c-4b57-9a55-0c1b6f1a2e11")
_DIR = {0: (1, 0), 90: (0, -1), 180: (-1, 0), 270: (0, 1)}  # sheet Y points down


def uid(*parts: str) -> str:
    return str(uuid.uuid5(_NS, "/".join(parts)))


def _r(v: float) -> float:
    return round(v, 4)


def _effects(*extra) -> list:
    return S("effects", S("font", S("size", 1.27, 1.27)), *extra)


def _prop(name: str, value: str, x: float, y: float, hide: bool = False) -> list:
    return S("property", name, value, S("at", _r(x), _r(y), 0),
             *([S("hide", Sym("yes"))] if hide else []), _effects(S("justify", Sym("left"))) if not hide else _effects())


def _body_corner(sym: symbols.Symbol) -> tuple[float, float]:
    """Left and top of the drawn body in symbol coordinates (Y up)."""
    pts = [(p.x, p.y) for p in sym.pins if p.angle in (270,)]
    for unit in find_all(sym.node, "symbol"):
        for shape in find_all(unit, "rectangle"):
            pts += [(float(q[1]), float(q[2])) for q in (find(shape, "start"), find(shape, "end"))]
        for shape in find_all(unit, "polyline"):
            pts += [(float(q[1]), float(q[2])) for q in find_all(find(shape, "pts"), "xy")]
    return (min(x for x, _ in pts), max(y for _, y in pts)) if pts else (0.0, 0.0)


def render(circuit: Circuit) -> str:
    netlist = circuit.netlist()
    pin_net = {node: net for net, nodes in netlist.items() for node in nodes}
    nc = {n for p in circuit.no_connects for n in circuit.resolve(p)}
    root = uid(circuit.name, "root")

    parts = [(c, False) for c in circuit.components]
    for i, n in enumerate((n for n in circuit.nets if n.external_power), 1):
        flag = Component(ref=f"#FLG{i:02d}", symbol="power:PWR_FLAG", footprint="", value="PWR_FLAG", block="supply flags")
        pin_net[(flag.ref, symbols.load(flag.symbol).pins[0].number)] = n.name
        parts.append((flag, True))

    grouped = any(c.block for c in circuit.components)
    where, body, paper = _arrange(circuit, parts, pin_net) if grouped else (_grid(parts), [], "A4")
    grounds = 0
    for c, is_flag in parts:
        sym = symbols.load(c.symbol)
        sx, sy = where[c.ref]
        left, top = _body_corner(sym)
        done: set[tuple[float, float]] = set()
        for p in sym.pins:
            x, y = _r(sx + p.x), _r(sy - p.y)
            key = (c.ref, p.number)
            if (x, y) in done:  # stacked pins share one connection point
                continue
            done.add((x, y))
            if key in nc:
                if p.etype != "no_connect":
                    body.append(S("no_connect", S("at", x, y), S("uuid", uid(circuit.name, c.ref, p.number, "nc"))))
                continue
            out = (p.angle + 180) % 360
            dx, dy = _DIR[out]
            ex, ey = _r(x + dx * STUB), _r(y + dy * STUB)
            body.append(S("wire", S("pts", S("xy", x, y), S("xy", ex, ey)),
                          S("stroke", S("width", 0), S("type", Sym("default"))),
                          S("uuid", uid(circuit.name, c.ref, p.number, "wire"))))
            if grouped and pin_net[key] == "GND" and out == 270:
                grounds += 1
                body.append(_ground(circuit.name, root, grounds, ex, ey))
                continue
            body.append(S("global_label", pin_net[key], S("shape", Sym("passive")), S("at", ex, ey, out),
                          _effects(S("justify", Sym("left" if out in (0, 90) else "right"))),
                          S("uuid", uid(circuit.name, c.ref, p.number, "label"))))
        if _beside(sym):
            tx, ty = sx + 3.81, sy
        else:  # text above the body
            tx, ty = sx + _text_x(sym, left), sy - top - 3.81
        node = S("symbol", S("lib_id", c.symbol), S("at", sx, sy, 0), S("unit", 1),
                 S("exclude_from_sim", Sym("no")), S("in_bom", Sym("no" if is_flag else "yes")),
                 S("on_board", Sym("yes")), S("dnp", Sym("no")), S("uuid", uid(circuit.name, c.ref)),
                 _prop("Reference", c.ref, tx, ty - 1.27, hide=is_flag),
                 _prop("Value", c.value, tx, ty + 1.27),
                 _prop("Footprint", c.footprint, sx, sy, hide=True),
                 _prop("Datasheet", sym.prop("Datasheet"), sx, sy, hide=True),
                 _prop("Description", sym.prop("Description"), sx, sy, hide=True))
        for k, v in sorted(c.attrs.items()):
            node.append(_prop(k, v, sx, sy, hide=True))
        for num in dict.fromkeys(p.number for p in sym.pins):
            node.append(S("pin", num, S("uuid", uid(circuit.name, c.ref, num))))
        node.append(S("instances", S("project", circuit.name,
                                     S("path", f"/{root}", S("reference", c.ref), S("unit", 1)))))
        body.append(node)

    used = dict.fromkeys([c.symbol for c, _ in parts] + (["power:GND"] if grounds else []))
    doc = S("kicad_sch", S("version", 20250114), S("generator", "aipcb"), S("generator_version", "10.0"),
            S("uuid", root), S("paper", paper), S("title_block", S("title", circuit.name)),
            S("lib_symbols", *(symbols.load(s).node for s in used)), *body,
            S("sheet_instances", S("path", "/", S("page", "1"))), S("embedded_fonts", Sym("no")))
    return dumps(doc) + "\n"


def _grid(parts) -> dict[str, tuple[float, float]]:
    return {c.ref: (_r(ORIGIN[0] + (i % COLS) * PITCH_X), _r(ORIGIN[1] + (i // COLS) * PITCH_Y)) for i, (c, _) in enumerate(parts)}


def _text_x(sym: symbols.Symbol, left: float) -> float:
    """Start of the text above a body: its left edge, or clear of labels on upward pins."""
    up = [p.x for p in sym.pins if p.angle == 270]
    return max(up) + 2.54 if up else left


def _beside(sym: symbols.Symbol) -> bool:
    return len(sym.pins) <= 2 and all(p.angle in (90, 270) for p in sym.pins)


def _ground(name: str, root: str, k: int, x: float, y: float) -> list:
    ref = f"#PWR{k:03d}"
    return S("symbol", S("lib_id", "power:GND"), S("at", x, y, 0), S("unit", 1), S("exclude_from_sim", Sym("no")), S("in_bom", Sym("yes")),
             S("on_board", Sym("yes")), S("dnp", Sym("no")), S("uuid", uid(name, ref)), _prop("Reference", ref, x, y, hide=True),
             _prop("Value", "GND", x, y, hide=True), _prop("Footprint", "", x, y, hide=True), S("pin", "1", S("uuid", uid(name, ref, "1"))),
             S("instances", S("project", name, S("path", f"/{root}", S("reference", ref), S("unit", 1)))))


def _extent(c: Component, pin_net: dict) -> tuple[float, float, float, float]:
    """Space taken left, right, up and down of the symbol origin, labels and text included."""
    sym = symbols.load(c.symbol)
    left, top = _body_corner(sym)
    e = [max(0.0, -left), max(0.0, left), max(0.0, top), 0.0]
    for p in sym.pins:
        net = pin_net.get((c.ref, p.number))
        out = (p.angle + 180) % 360
        reach = 0 if net is None else STUB + (3.81 if net == "GND" and out == 270 else 3.0 + 1.1 * len(net))
        dx, dy = _DIR[out]
        x, y = p.x + dx * reach, -p.y + dy * reach
        e = [max(e[0], -x), max(e[1], x), max(e[2], -y), max(e[3], y)]
    text = 1.15 * max(len(c.ref), len(c.value))
    if _beside(sym):
        e[1] = max(e[1], 3.81 + text)
    else:
        e[1], e[2] = max(e[1], _text_x(sym, left) + text), max(e[2], top + 6.35)
    return tuple(e)


def _shelves(items: list[tuple[str, float, float]], width: float, gap: float) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Place boxes left to right in rows; returns corners and the overall size."""
    pos, x, y, row, wide = {}, 0.0, 0.0, 0.0, 0.0
    for key, w, h in items:
        if x and x + w > width:
            x, y, row = 0.0, y + row + gap, 0.0
        pos[key] = (x, y)
        x += w + gap
        row, wide = max(row, h), max(wide, x - gap)
    return pos, wide, y + row


PAPERS = {"A4": (297, 210), "A3": (420, 297), "A2": (594, 420), "A1": (841, 594)}
_snap = lambda v: _r(math.ceil(v / 1.27 - 1e-9) * 1.27)


def _arrange(circuit: Circuit, parts, pin_net) -> tuple[dict[str, tuple[float, float]], list[list], str]:
    """One framed area per functional block, main chip first, areas in design order."""
    groups: dict[str, list[Component]] = {}
    for c, _ in parts:
        groups.setdefault(c.block, []).append(c)
    inner, boxes = {}, []
    for name, cs in groups.items():
        cs = sorted(cs, key=lambda c: -len({(p.x, p.y) for p in symbols.load(c.symbol).pins}) if len(symbols.load(c.symbol).pins) > 2 else 0)
        ext = {c.ref: _extent(c, pin_net) for c in cs}
        sizes = [(c.ref, _snap(ext[c.ref][0] + ext[c.ref][1]), _snap(ext[c.ref][2] + ext[c.ref][3])) for c in cs]
        area = sum((w + 3) * (h + 3) for _, w, h in sizes)
        pos, w, h = _shelves(sizes, max(math.sqrt(area * 1.7), max(w for _, w, _ in sizes)), 3.81)
        inner[name] = {r: (x + _snap(ext[r][0]), y + _snap(ext[r][2])) for r, (x, y) in pos.items()}
        boxes.append((name, _snap(w + 7.62), _snap(h + 12.7)))
    for paper, (pw, ph) in PAPERS.items():
        pos, w, h = _shelves(boxes, pw - 30, 5.08)
        if w <= pw - 30 and h <= ph - 60:  # leaves room for the title block
            break
    else:
        raise ValueError("schematic does not fit on one A1 sheet")
    where, art = {}, []
    for name, w, h in boxes:
        bx, by = _snap(15.24 + pos[name][0]), _snap(15.24 + pos[name][1])
        art.append(S("rectangle", S("start", bx, by), S("end", _r(bx + w), _r(by + h)), S("stroke", S("width", 0.15), S("type", Sym("dash"))),
                     S("fill", S("type", Sym("none"))), S("uuid", uid(circuit.name, name, "frame"))))
        art.append(S("text", name, S("exclude_from_sim", Sym("no")), S("at", _r(bx + 1.27), _r(by + 3.81), 0),
                     S("effects", S("font", S("size", 2.0, 2.0), S("bold", Sym("yes"))), S("justify", Sym("left"), Sym("bottom"))), S("uuid", uid(circuit.name, name, "title"))))
        for r, (x, y) in inner[name].items():
            where[r] = (_snap(bx + 3.81 + x), _snap(by + 7.62 + y))
    return where, art, paper


def write(circuit: Circuit, path: Path) -> None:
    path.write_text(render(circuit), encoding="utf-8", newline="\n")
