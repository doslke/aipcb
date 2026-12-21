"""Write a .kicad_sch from a Circuit. Output is deterministic."""
from __future__ import annotations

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
        flag = Component(ref=f"#FLG{i:02d}", symbol="power:PWR_FLAG", footprint="", value="PWR_FLAG")
        pin_net[(flag.ref, symbols.load(flag.symbol).pins[0].number)] = n.name
        parts.append((flag, True))

    body: list[list] = []
    for idx, (c, is_flag) in enumerate(parts):
        sym = symbols.load(c.symbol)
        sx = _r(ORIGIN[0] + (idx % COLS) * PITCH_X)
        sy = _r(ORIGIN[1] + (idx // COLS) * PITCH_Y)
        left, top = _body_corner(sym)
        done: set[tuple[float, float]] = set()
        for p in sym.pins:
            x, y = _r(sx + p.x), _r(sy - p.y)
            key = (c.ref, p.number)
            if (x, y) in done:  # stacked pins share one connection point
                continue
            done.add((x, y))
            if key in nc:
                body.append(S("no_connect", S("at", x, y), S("uuid", uid(circuit.name, c.ref, p.number, "nc"))))
                continue
            out = (p.angle + 180) % 360
            dx, dy = _DIR[out]
            ex, ey = _r(x + dx * STUB), _r(y + dy * STUB)
            body.append(S("wire", S("pts", S("xy", x, y), S("xy", ex, ey)),
                          S("stroke", S("width", 0), S("type", Sym("default"))),
                          S("uuid", uid(circuit.name, c.ref, p.number, "wire"))))
            body.append(S("global_label", pin_net[key], S("shape", Sym("passive")), S("at", ex, ey, out),
                          _effects(S("justify", Sym("left" if out in (0, 90) else "right"))),
                          S("uuid", uid(circuit.name, c.ref, p.number, "label"))))
        vertical = all(p.angle in (90, 270) for p in sym.pins)
        if vertical and len(sym.pins) <= 2:  # text beside the body
            tx, ty = sx + 3.81, sy
        else:  # text above the body
            tx, ty = sx + left, sy - top - 3.81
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

    used = dict.fromkeys(c.symbol for c, _ in parts)
    doc = S("kicad_sch", S("version", 20250114), S("generator", "aipcb"), S("generator_version", "10.0"),
            S("uuid", root), S("paper", "A4"), S("title_block", S("title", circuit.name)),
            S("lib_symbols", *(symbols.load(s).node for s in used)), *body,
            S("sheet_instances", S("path", "/", S("page", "1"))), S("embedded_fonts", Sym("no")))
    return dumps(doc) + "\n"


def write(circuit: Circuit, path: Path) -> None:
    path.write_text(render(circuit), encoding="utf-8", newline="\n")
