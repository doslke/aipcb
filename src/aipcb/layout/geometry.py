"""Footprint outlines and pads in millimetres, KiCad orientation (Y down)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .. import config
from ..sexpr import find, find_all, loads

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass(frozen=True)
class Pad:
    num: str
    x: float
    y: float
    w: float  # size along footprint X with the pad's own rotation applied
    h: float
    through: bool


@dataclass(frozen=True)
class Footprint:
    name: str
    pads: tuple[Pad, ...]
    body: tuple[Rect, ...]  # courtyard as rectangles
    box: Rect
    keepout: tuple[Rect, ...]  # areas where copper is forbidden


def turn(x: float, y: float, rot: int) -> tuple[float, float]:
    """Rotate counter-clockwise as seen on screen."""
    return {0: (x, y), 90: (y, -x), 180: (-x, -y), 270: (-y, x)}[rot % 360]


def turn_rect(r: Rect, rot: int) -> Rect:
    a, b = turn(r[0], r[1], rot), turn(r[2], r[3], rot)
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def _outline(node: list, layer: str) -> list[tuple[float, float, float, float]]:
    seg = []
    for kind in ("fp_line", "fp_rect", "fp_poly", "fp_circle", "fp_arc"):
        for s in find_all(node, kind):
            if not find(s, "layer") or find(s, "layer")[1] != layer:
                continue
            p = [(float(q[1]), float(q[2])) for k in ("start", "mid", "end", "center") if (q := find(s, k))]
            if kind == "fp_line":
                seg.append((*p[0], *p[1]))
            elif kind == "fp_poly":
                pts = [(float(q[1]), float(q[2])) for q in find_all(find(s, "pts"), "xy")]
                seg += [(*u, *v) for u, v in zip(pts, pts[1:] + pts[:1])]
            elif kind == "fp_circle":
                (ex, ey), (cx, cy) = p[0], p[1]
                r = ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5
                seg += _box_segments((cx - r, cy - r, cx + r, cy + r))
            else:
                xs, ys = [q[0] for q in p], [q[1] for q in p]
                seg += _box_segments((min(xs), min(ys), max(xs), max(ys)))
    return seg


def _box_segments(r: Rect):
    x0, y0, x1, y1 = r
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def _slabs(seg) -> tuple[Rect, ...]:
    """Cover an outline with horizontal slices; never smaller than the outline."""
    ys = sorted({round(v, 3) for s in seg for v in (s[1], s[3])})
    out: list[Rect] = []
    for y0, y1 in zip(ys, ys[1:]):
        if y1 - y0 < 0.02:
            continue
        xs = []
        for ax, ay, bx, by in seg:
            lo, hi = min(ay, by), max(ay, by)
            if hi <= y0 + 1e-6 or lo >= y1 - 1e-6:
                continue
            for y in (max(lo, y0), min(hi, y1)):
                xs.append(ax if ay == by else ax + (bx - ax) * (y - ay) / (by - ay))
        if xs:
            r = (min(xs), y0, max(xs), y1)
            if out and abs(out[-1][0] - r[0]) < 0.05 and abs(out[-1][2] - r[2]) < 0.05 and abs(out[-1][3] - y0) < 0.05:
                r = (min(out[-1][0], r[0]), out.pop()[1], max(r[2], xs and max(xs)), y1)
            out.append(r)
    return tuple(out)


@lru_cache
def load(name: str) -> Footprint:
    lib, _, item = name.partition(":")
    node = loads((config.footprint_dir() / f"{lib}.pretty" / f"{item}.kicad_mod").read_text(encoding="utf-8"))
    pads = []
    for p in find_all(node, "pad"):
        at, size = find(p, "at"), find(p, "size")
        w, h = float(size[1]), float(size[2])
        if len(at) > 3 and round(float(at[3])) % 180 == 90:
            w, h = h, w
        prim = find(p, "primitives")
        x, y = float(at[1]), float(at[2])
        if prim:  # custom pad: use the extent of its shapes
            pts = [(float(q[1]), float(q[2])) for g in prim if isinstance(g, list) and (c := find(g, "pts")) for q in find_all(c, "xy")]
            if pts:
                x0, x1 = min(q[0] for q in pts), max(q[0] for q in pts)
                y0, y1 = min(q[1] for q in pts), max(q[1] for q in pts)
                x, y, w, h = x + (x0 + x1) / 2, y + (y0 + y1) / 2, max(w, x1 - x0), max(h, y1 - y0)
        if p[1]:
            pads.append(Pad(p[1], x, y, w, h, p[2] in ("thru_hole", "np_thru_hole")))
    seg = _outline(node, "F.CrtYd")
    if not seg:
        raise ValueError(f"{name} has no courtyard")
    box = (min(min(s[0], s[2]) for s in seg), min(min(s[1], s[3]) for s in seg), max(max(s[0], s[2]) for s in seg), max(max(s[1], s[3]) for s in seg))
    body = _slabs(seg)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    if sum(map(area, body)) > 0.85 * area(box):  # nearly a rectangle: keep it simple
        body = (box,)
    keep = []
    for z in find_all(node, "zone"):
        if find(z, "keepout"):
            pts = [(float(q[1]), float(q[2])) for q in find_all(find(find(z, "polygon"), "pts"), "xy")]
            keep.append((min(q[0] for q in pts), min(q[1] for q in pts), max(q[0] for q in pts), max(q[1] for q in pts)))
    return Footprint(name, tuple(pads), body, box, tuple(keep))
