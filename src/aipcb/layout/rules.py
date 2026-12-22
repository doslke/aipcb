"""Layout rules that DRC cannot check, and a score for comparing legal boards.

Works on the finished board's geometry, not on what the placer meant to do.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from ..design.compose import GND
from ..design.rules import Board, Finding, match_caps
from . import intent
from .router import LAYERS, fill_shape

LAYOUT_RULES = {
    "LR01": "decoupling capacitors close to their pins",
    "LR03": "connectors on the board edge, facing out",
    "LR04": "no copper in antenna and sensor clearance areas",
    "LR05": "sensors away from hot parts",
    "LR06": "parts on the side of the board that was asked for",
    "LR10": "tracks wide enough for their current",
    "LR11": "small switching loop",
    "LR12": "feedback kept away from the switch node",
    "LR13": "ground under fast signals",
    "LR14": "USB data lines short and matched",
}


@dataclass
class Layout:
    """A routed board: geometry dump plus the electrical view of it."""
    b: Board
    d: dict
    width: float
    height: float
    pads: dict[tuple[str, str], list[dict]] = field(default_factory=dict)

    def __post_init__(self):
        self.pads = defaultdict(list)
        self.by_ref = defaultdict(list)
        for p in self.d["pads"]:
            self.pads[p["ref"], p["num"]].append(p)
            self.by_ref[p["ref"]].append(p)
        self.ground = {}
        for l in LAYERS:
            g = [fill_shape(f) for f in self.d["fills"][l] if f["net"] == GND]
            self.ground[l] = shapely.union_all(g) if g else Polygon()
        self.tracks = defaultdict(list)
        for t in self.d["tracks"]:
            self.tracks[t["net"]].append(t)

    def gap(self, a: tuple[str, str], b: tuple[str, str]) -> float:
        return min(math.dist((p["x"], p["y"]), (q["x"], q["y"])) for p in self.pads[a] for q in self.pads[b])

    def shape(self, ref: str):
        return MultiPoint([c for p in self.by_ref[ref] for c in p["poly"]]).convex_hull

    def copper(self, net: str, layer: str | None = None):
        s = [LineString([t["a"], t["b"]]).buffer(t["w"] / 2) for t in self.tracks[net] if layer in (None, t["layer"])]
        s += [Polygon(p["poly"]) for p in self.d["pads"] if p["net"] == net and (layer is None or layer in p["layers"])]
        return shapely.union_all(s) if s else Polygon()

    def length(self, net: str) -> float:
        return sum(math.dist(t["a"], t["b"]) for t in self.tracks[net])

    def uncovered(self, net: str) -> tuple[float, float]:
        """(track length with no ground opposite, total length)."""
        bad = total = 0.0
        for t in self.tracks[net]:
            line = LineString([t["a"], t["b"]])
            other = self.ground[LAYERS[1 - LAYERS.index(t["layer"])]]
            total += line.length
            bad += line.length - line.intersection(other).length
        return bad, total


def width_for(amp: float, rise: float = 10.0) -> float:
    """IPC-2221 width in mm for an outer layer of 1 oz copper."""
    if amp <= 0:
        return 0.0
    area = (amp / (0.048 * rise ** 0.44)) ** (1 / 0.725)  # square mil
    return area / 1.37 * 0.0254


def check(l: Layout) -> list[Finding]:
    b, out = l.b, []

    def add(rule, sev, refs, nets, msg, fix=""):
        out.append(Finding(rule, sev, refs, nets, msg, fix))

    for q, chip, pin, net in match_caps(b)[0]:
        c = b.chips[chip]
        small = b.val(q, "capacitance") < 0.9e-6
        target = b.on(b.net(chip, c.sw), "inductor")[0] if pin == "@out" or c.kind == "buck" and pin == c.fb else chip
        mine = next((r, n) for r, n in b.nets[net] if r == q)
        d = min(l.gap(mine, (r, n)) for r, n in b.nets[net] if r == target)
        want, worst = (3.5, 6.0) if small or c.kind == "buck" and pin == c.vin else (8.0, 15.0)
        if d > want:
            add("LR01", "error" if d > worst else "warn", [q, chip], [net], f"{q} is {d:.1f} mm from {target}, aim for {want:g} mm", f"move {q} next to {target}")

    for r, c in b.chips.items():
        if c.key not in intent.EDGE:
            continue
        s = l.shape(r)
        x0, y0, x1, y1 = s.bounds
        near = min(x0, y0, l.width - x1, l.height - y1)
        if near > 8.5 if c.kind == "mcu" else near > 4.0:
            add("LR03", "error", [r], [], f"{r} ({c.key}) is {near:.1f} mm from the nearest edge", "move it to the edge")

    for k in l.d["keepouts"]:
        zone = Polygon(k["poly"]).buffer(0)
        metal = shapely.union_all([l.ground[x] for x in k["layers"]] + [LineString([t["a"], t["b"]]).buffer(t["w"] / 2) for t in l.d["tracks"] if t["layer"] in k["layers"]])
        if zone.intersection(metal).area > 0.01:
            x, y = zone.centroid.x, zone.centroid.y
            add("LR04", "error", [], [], f"copper reaches into the no-copper area around ({x:.1f}, {y:.1f})")

    it = intent.derive(b)
    for hot, sensor, _ in it.apart:
        d = l.shape(hot).distance(l.shape(sensor))
        if d < 8:
            add("LR05", "error" if d < 3 else "warn", [sensor, hot], [], f"{sensor} is {d:.1f} mm from {hot}, which gets warm; readings will be high", "move the sensor away")

    for r, side in b.sides.items():
        x, y = l.shape(r).centroid.coords[0]
        off = {"left": x / l.width, "right": 1 - x / l.width, "top": y / l.height, "bottom": 1 - y / l.height}[side]
        if off > 0.35:
            add("LR06", "error" if off > 0.45 else "warn", [r], [], f"{r} was asked to be at the {side} but sits {off:.0%} of the way across", f"move {r} to the {side}")

    for net, v in b.volts.items():
        if net == GND or not l.tracks[net]:
            continue
        i = b.draw(net)
        need, have = width_for(i), min(t["w"] for t in l.tracks[net])
        if have < need:
            add("LR10", "error", [], [net], f"{net} carries {i:.2f} A and narrows to {have:.2f} mm; it needs {need:.2f} mm")

    for r, c in b.of_kind("buck"):
        vin, sw, fb = b.net(r, c.vin), b.net(r, c.sw), b.net(r, c.fb)
        caps = [q for q in b.on(vin, "mlcc") if b.across(q, vin) == GND]
        pin = lambda net, ref: [(p["x"], p["y"]) for p in l.by_ref[ref] if p["net"] == net]
        loops = [MultiPoint(pin(vin, r) + pin(GND, r) + pin(vin, q) + pin(GND, q)).convex_hull.area for q in caps]
        if loops and min(loops) > 12:
            add("LR11", "error" if min(loops) > 30 else "warn", [r], [vin], f"input loop of {r} encloses {min(loops):.0f} mm2, aim for under 12", "move the input capacitor closer")
        sw_len = l.length(sw)
        if sw_len > 12:
            add("LR11", "warn", [r], [sw], f"switch node {sw} is {sw_len:.0f} mm long and will radiate", "move the inductor closer")
        if c.vref is not None:
            fb_tracks = [LineString([t["a"], t["b"]]) for t in l.tracks[fb]]
            d = min((x.distance(l.copper(sw)) for x in fb_tracks), default=9.0)
            if l.length(fb) > 15 or d < 0.3:
                add("LR12", "warn", [r], [fb, sw], f"feedback net is {l.length(fb):.0f} mm long and comes within {d:.2f} mm of the switch node")

    for r, c in b.of_kind("connector"):
        nets = [b.net(r, p) for p in ("D+", "D-")] if c.key == "USB-C-16P" else []
        if len(nets) == 2 and all(nets) and all(l.tracks[n] for n in nets):
            a, z = (l.length(n) for n in nets)
            if max(a, z) > 120:
                add("LR14", "warn", [r], nets, f"USB data lines are {max(a, z):.0f} mm long")
            for n in nets:
                bad, total = l.uncovered(n)
                if bad > 0.35 * total:
                    add("LR13", "warn", [r], [n], f"{n} runs {bad:.0f} of {total:.0f} mm without ground on the other side", "keep tracks out from under it")
    return out


def spread(points: list[tuple[float, float]]) -> float:
    """Length of the shortest tree joining points, measured along the axes."""
    if len(points) < 2:
        return 0.0
    dist = {i: math.inf for i in range(1, len(points))}
    cur, total = 0, 0.0
    while dist:
        for i in dist:
            dist[i] = min(dist[i], abs(points[i][0] - points[cur][0]) + abs(points[i][1] - points[cur][1]))
        cur = min(dist, key=dist.get)
        total += dist.pop(cur)
    return total


def score(l: Layout, findings: list[Finding]) -> dict[str, float]:
    """Lower is better. Compared left to right: errors, warnings, then the weighted cost."""
    detour, bad, total = 0.0, 0.0, 0.0
    for net in l.b.nets:
        if net == GND or not l.tracks[net]:
            continue
        ideal = spread([(p["x"], p["y"]) for p in l.d["pads"] if p["net"] == net])
        detour += max(0.0, l.length(net) - ideal)
        if net not in l.b.volts:
            u, t = l.uncovered(net)
            bad, total = bad + u, total + t
    vias = sum(v["net"] != GND for v in l.d["vias"])
    area = l.width * l.height
    return {"errors": sum(f.severity == "error" for f in findings), "warnings": sum(f.severity == "warn" for f in findings),
            "cost": round(1.0 * detour + 1.5 * vias + 0.6 * bad + 0.01 * area, 2), "detour_mm": round(detour, 1), "vias": vias,
            "no_ground_mm": round(bad, 1), "signal_mm": round(total, 1), "area_mm2": round(area, 1)}
