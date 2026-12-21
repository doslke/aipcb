"""Grid router for single connections: critical nets, repairs and later fine tuning.

It works on the geometry dump of a board and returns tracks and vias to add. KiCad's
DRC remains the judge of whether the result is legal.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

LAYERS = ("F.Cu", "B.Cu")


@dataclass
class Route:
    tracks: list[dict] = field(default_factory=list)
    vias: list[dict] = field(default_factory=list)
    length: float = 0.0

    def ops(self, locked: bool = False) -> list[dict]:
        return [{"op": "track", "locked": locked, **t} for t in self.tracks] + [{"op": "via", "locked": locked, **v} for v in self.vias]


def fill_shape(fill: dict) -> Polygon:
    p = Polygon(fill["outer"], [h for h in fill["holes"] if len(h) > 2])
    return p if p.is_valid else p.buffer(0)


class Router:
    def __init__(self, dump: dict, width: float, height: float, step: float = 0.1, clearance: float = 0.15, edge: float = 0.3):
        self.d, self.w, self.h, self.step, self.clear, self.edge = dump, width, height, step, clearance, edge
        self.nx, self.ny = int(round(width / step)) + 1, int(round(height / step)) + 1
        gx, gy = np.meshgrid(np.arange(self.nx) * step, np.arange(self.ny) * step, indexing="ij")
        self.gx, self.gy = gx.ravel(), gy.ravel()

    # -- obstacles ---------------------------------------------------------------
    def _items(self, net: str, layer: str):
        """Copper of other nets on a layer, as shapes."""
        for p in self.d["pads"]:
            if layer in p["layers"] and (p["net"] != net or not net):
                yield Polygon(p["poly"])
        for t in self.d["tracks"]:
            if t["layer"] == layer and t["net"] != net:
                yield LineString([t["a"], t["b"]]).buffer(t["w"] / 2)
        for v in self.d["vias"]:
            if v["net"] != net:
                yield Point(v["x"], v["y"]).buffer(v["d"] / 2)

    def _mask(self, shapes, grow: float) -> np.ndarray:
        m = np.zeros(self.nx * self.ny, bool)
        s = self.step
        for g in shapes:
            g = g.buffer(grow)
            x0, y0, x1, y1 = g.bounds
            i0, i1 = max(0, math.floor(x0 / s)), min(self.nx - 1, math.ceil(x1 / s))
            j0, j1 = max(0, math.floor(y0 / s)), min(self.ny - 1, math.ceil(y1 / s))
            if i0 > i1 or j0 > j1:
                continue
            ix = (np.arange(i0, i1 + 1)[:, None] * self.ny + np.arange(j0, j1 + 1)[None, :]).ravel()
            m[ix] |= shapely.contains_xy(g, self.gx[ix], self.gy[ix])
        return m

    def blocked(self, net: str, half: float, avoid=()) -> list[np.ndarray]:
        """For each layer, grid points where the centre of copper of this half-width may not go."""
        out = []
        m = self.edge + half
        rim = (self.gx < m) | (self.gy < m) | (self.gx > self.w - m) | (self.gy > self.h - m)
        for l in LAYERS:
            keep = [Polygon(k["poly"]).buffer(0) for k in self.d["keepouts"] if l in k["layers"]] + [box(*a) for a in avoid]
            zone = self._mask(keep, half) | rim
            # hair of slack so that rounding to the grid never costs clearance
            out.append(self._mask(self._items(net, l), half + self.clear + 0.005) | zone)
        return out

    # -- search -------------------------------------------------------------------
    def route(self, net: str, start: list[dict], goal: list[dict], width: float, via=(0.6, 0.3), via_cost: float = 4.0,
              back_cost: float = 1.0, avoid=(), limit: int = 400_000) -> Route | None:
        """Cheapest path between two groups of pads or points ({"x","y","layers"})."""
        s = self.step
        block = self.blocked(net, width / 2, avoid)
        vb = self.blocked(net, via[0] / 2, avoid)
        holes = self._mask([Point(p["x"], p["y"]).buffer(p["hole"] / 2) for p in self.d["pads"] + self.d["vias"] if p["hole"]], via[1] / 2 + 0.25)
        via_ok = ~(vb[0] | vb[1] | holes)
        free = [~b for b in block]
        cells = lambda ps: {(LAYERS.index(l), int(round(p["x"] / s)), int(round(p["y"] / s))) for p in ps for l in p["layers"]}
        starts, goals = cells(start), cells(goal)
        for l, i, j in starts | goals:  # pad centres are always allowed for their own net
            if 0 <= i < self.nx and 0 <= j < self.ny:
                free[l][i * self.ny + j] = True
        gx0, gx1 = min(g[1] for g in goals), max(g[1] for g in goals)
        gy0, gy1 = min(g[2] for g in goals), max(g[2] for g in goals)

        def h(i, j):
            dx, dy = max(gx0 - i, 0, i - gx1), max(gy0 - j, 0, j - gy1)
            return max(dx, dy) + 0.4142 * min(dx, dy)

        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        best = {c: 0.0 for c in starts}
        came: dict = {}
        heap = [(h(c[1], c[2]), 0.0, c, -1) for c in starts]
        heapq.heapify(heap)
        seen: set = set()
        vc = via_cost / s
        while heap:
            _, g, c, way = heapq.heappop(heap)
            if c in seen:
                continue
            seen.add(c)
            if c in goals:
                return self._finish(net, c, came, width, via)
            if len(seen) > limit:
                return None
            l, i, j = c
            unit = 1.0 if l == 0 else back_cost
            for k, (di, dj, d) in enumerate(moves):
                a, b = i + di, j + dj
                if not (0 <= a < self.nx and 0 <= b < self.ny) or not free[l][a * self.ny + b]:
                    continue
                n = (l, a, b)
                ng = g + d * unit + (0.3 if way not in (-1, k) else 0.0)
                if ng < best.get(n, math.inf):
                    best[n] = ng
                    came[n] = c
                    heapq.heappush(heap, (ng + h(a, b), ng, n, k))
            if via_ok[i * self.ny + j]:
                n = (1 - l, i, j)
                if ng_ok(best, n, g + vc) and free[1 - l][i * self.ny + j]:
                    best[n] = g + vc
                    came[n] = c
                    heapq.heappush(heap, (g + vc + h(i, j), g + vc, n, -1))
        return None

    def _finish(self, net, c, came, width, via) -> Route:
        path = [c]
        while c in came:
            c = came[c]
            path.append(c)
        path.reverse()
        s, out, i = self.step, Route(), 0
        pos = lambda q: [round(q[1] * s, 3), round(q[2] * s, 3)]
        while i < len(path) - 1:
            a, b = path[i], path[i + 1]
            if a[0] != b[0]:
                x, y = pos(a)
                out.vias.append({"net": net, "x": x, "y": y, "d": via[0], "hole": via[1]})
                i += 1
                continue
            step = (b[1] - a[1], b[2] - a[2])
            k = i + 1
            while k + 1 < len(path) and path[k + 1][0] == a[0] and (path[k + 1][1] - path[k][1], path[k + 1][2] - path[k][2]) == step:
                k += 1
            out.tracks.append({"net": net, "layer": LAYERS[a[0]], "a": pos(a), "b": pos(path[k]), "w": width})
            out.length += math.dist(pos(a), pos(path[k]))
            i = k
        return out

    def commit(self, r: Route) -> None:
        self.d["tracks"] += [dict(t, locked=True) for t in r.tracks]
        self.d["vias"] += r.vias


def ng_ok(best: dict, n, g: float) -> bool:
    return g < best.get(n, math.inf)


def stitching(dump: dict, width: float, height: float, net: str = "GND", pitch: float = 5.0, via=(0.6, 0.3)) -> list[dict]:
    """Vias that tie the front and back ground pours together wherever both have room."""
    both = None
    for l in LAYERS:
        g = shapely.union_all([fill_shape(f) for f in dump["fills"][l] if f["net"] == net]) if dump["fills"][l] else Polygon()
        g = g.buffer(-(via[0] / 2 + 0.05))
        both = g if both is None else both.intersection(g)
    holes = [(p["x"], p["y"], p["hole"]) for p in dump["pads"] + dump["vias"] if p["hole"]]
    pads = [Polygon(p["poly"]) for p in dump["pads"]]
    have = [(v["x"], v["y"]) for v in dump["vias"] if v["net"] == net]
    have += [(p["x"], p["y"]) for p in dump["pads"] if p["net"] == net and p["hole"]]
    # A via beside the end of a ground track would leave that end off-centre.
    ends = [q for t in dump["tracks"] if t["net"] == net for q in (t["a"], t["b"])]
    out = []
    fine = 0.5
    spots = [(i * fine, j * fine) for i in range(1, int(width / fine)) for j in range(1, int(height / fine))]
    # Visit coarse-grid points first so that vias end up evenly spread.
    spots.sort(key=lambda p: (round(min(p[0] % pitch, pitch - p[0] % pitch) + min(p[1] % pitch, pitch - p[1] % pitch), 3), p))
    for x, y in spots:
        if any(math.hypot(x - a, y - b) < pitch * 0.8 for a, b in have):
            continue
        q = Point(x, y)
        if not both.contains(q) or any(math.hypot(x - a, y - b) < h / 2 + via[1] / 2 + 0.3 for a, b, h in holes) or any(p.distance(q) < via[0] / 2 + 0.1 for p in pads) or any(math.hypot(x - a, y - b) < via[0] / 2 + 0.05 for a, b in ends):
            continue
        have.append((x, y))
        holes.append((x, y, via[1]))
        out.append({"op": "via", "net": net, "x": x, "y": y, "d": via[0], "hole": via[1]})
    return out
