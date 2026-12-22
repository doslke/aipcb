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
            # A diagonal step passes a corner closer than either of its grid points does.
            slack = lambda r: r - math.sqrt(max(0.0, r * r - self.step ** 2 / 2)) + 0.002
            zone = self._mask(keep, half + slack(half)) | rim
            out.append(self._mask(self._items(net, l), half + self.clear + slack(half + self.clear)) | zone)
        return out

    def free_near(self, net: str, x: float, y: float, width: float, avoid=(), reach: float = 2.0) -> list[dict]:
        """For each layer, the point nearest to x, y where a track of this net may run."""
        out = []
        far = np.hypot(self.gx - x, self.gy - y)
        for l, b in zip(LAYERS, self.blocked(net, width / 2, avoid)):
            d = np.where(b, np.inf, far)
            k = int(np.argmin(d))
            if d[k] <= reach:
                out.append({"x": round(float(self.gx[k]), 3), "y": round(float(self.gy[k]), 3), "layers": [l], "off": float(d[k])})
        return [p for p in out if p["off"] <= min(q["off"] for q in out) + 0.5]

    # -- search -------------------------------------------------------------------
    def route(self, net: str, start: list[dict], goal: list[dict], width: float, via=(0.6, 0.3), via_cost: float = 4.0,
              back_cost: float = 1.0, avoid=(), limit: int = 400_000) -> Route | None:
        """Cheapest path between two groups of pads or points ({"x","y","layers"})."""
        s = self.step
        block = self.blocked(net, width / 2, avoid)
        vb = self.blocked(net, via[0] / 2, avoid)
        holes = self._mask([Point(p["x"], p["y"]).buffer(p["hole"] / 2) for p in self.d["pads"] + self.d["vias"] if p["hole"]], via[1] / 2 + 0.25)
        via_ok = ~(vb[0] | vb[1] | holes)
        # A via that swallows the end of a track without sitting on it is a fault, so keep away from ends or land exactly on one.
        ends = [e for t in self.d["tracks"] if t["net"] == net for e in (t["a"], t["b"])]
        via_ok &= ~self._mask([Point(e) for e in ends], via[0] / 2 + 0.02)
        for p in start + goal:
            i, j = int(round(p["x"] / s)), int(round(p["y"] / s))
            if p.get("d") == 0 and 0 <= i < self.nx and 0 <= j < self.ny and not (vb[0] | vb[1] | holes)[i * self.ny + j]:
                via_ok[i * self.ny + j] = True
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
                # Tracks must end in the middle of a via, which need not lie on the grid.
                exact = {(LAYERS.index(l), int(round(p["x"] / s)), int(round(p["y"] / s))): [p["x"], p["y"]] for p in start + goal if "d" in p for l in p["layers"]}
                return self._finish(net, c, came, width, via, exact)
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

    def _finish(self, net, c, came, width, via, exact=None) -> Route:
        path = [c]
        while c in came:
            c = came[c]
            path.append(c)
        path.reverse()
        s, out, i = self.step, Route(), 0
        ends = {q[1:]: exact[q] for q in (path[0], path[-1]) if exact and q in exact}  # on either layer: the end may be a via
        pos = lambda q: list(ends.get(q[1:]) or (round(q[1] * s, 3), round(q[2] * s, 3)))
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


def bridges(dump: dict, width: float, height: float, net: str = "GND", via=(0.6, 0.3), stuck: list | None = None) -> list[dict]:
    """Vias, or failing that short tracks, that join separated pieces of a poured net to the largest one.

    Pads that cannot be reached are added to stuck as (part, pin).
    """
    nodes = [({l}, fill_shape(f), None) for l in LAYERS for f in dump["fills"][l] if f["net"] == net]
    nodes += [(set(p["layers"]), Polygon(p["poly"]), p) for p in dump["pads"] if p["net"] == net]
    nodes += [(set(LAYERS), Point(v["x"], v["y"]).buffer(v["d"] / 2), v | {"layers": list(LAYERS)}) for v in dump["vias"] if v["net"] == net]
    nodes += [({t["layer"]}, LineString([t["a"], t["b"]]).buffer(t["w"] / 2), None) for t in dump["tracks"] if t["net"] == net]
    root = list(range(len(nodes)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    tree = shapely.STRtree([n[1] for n in nodes])
    for i, (la, ga, _) in enumerate(nodes):
        for j in tree.query(ga):
            if j > i and la & nodes[j][0] and ga.intersects(nodes[j][1]):
                root[find(int(j))] = find(i)
    groups: dict[int, list] = {}
    for i, n in enumerate(nodes):
        groups.setdefault(find(i), []).append(n)
    if len(groups) < 2:
        return []
    order = sorted(groups.values(), key=lambda g: -sum(n[1].area for n in g if n[2] is None))
    main, out = order[0], []
    holes = [(p["x"], p["y"], p["hole"]) for p in dump["pads"] + dump["vias"] if p["hole"]]
    pads = shapely.union_all([Polygon(p["poly"]) for p in dump["pads"]])
    ends = [q for t in dump["tracks"] if t["net"] == net for q in (t["a"], t["b"])]
    copper = lambda g, l: shapely.union_all([n[1] for n in g if l in n[0] and n[2] is None])
    for g in order[1:]:
        if not any(n[2] for n in g):
            continue  # copper that touches no pad is removed by the filler
        spot = None
        for a, b in (LAYERS, LAYERS[::-1]):
            room = copper(g, a).intersection(copper(main, b)).buffer(-(via[0] / 2 + 0.05)).difference(pads.buffer(via[0] / 2 + 0.1))
            if room.is_empty:
                continue
            x0, y0, x1, y1 = room.bounds
            for x in np.arange(math.ceil(x0 * 10) / 10, x1 + 1e-9, 0.1):
                for y in np.arange(math.ceil(y0 * 10) / 10, y1 + 1e-9, 0.1):
                    if room.contains(Point(x, y)) and all(math.hypot(x - p, y - q) >= h / 2 + via[1] / 2 + 0.3 for p, q, h in holes) and all(math.hypot(x - p, y - q) >= via[0] / 2 + 0.05 for p, q in ends):
                        spot = (round(float(x), 2), round(float(y), 2))
                        break
                if spot:
                    break
            if spot:
                break
        if spot:
            out.append({"op": "via", "net": net, "x": spot[0], "y": spot[1], "d": via[0], "hole": via[1]})
            holes.append((*spot, via[1]))
        else:
            got = Router(dump, width, height).route(net, [n[2] for n in g if n[2]], [n[2] for n in main if n[2]], 0.2)
            if got is None:
                if stuck is not None:
                    stuck += [(n[2]["ref"], n[2]["num"]) for n in g if n[2] and "ref" in n[2]]
                continue
            out += got.ops()
        main = main + g
    return out
