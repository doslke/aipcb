"""Automatic placement by simulated annealing. Same seed, same result."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import geometry
from .geometry import Rect, turn, turn_rect
from .intent import Intent

GRID = 0.1
GAP = 0.2  # extra room between courtyards
SIDES = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
FACING = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}


@dataclass
class Spot:
    x: float
    y: float
    rot: int
    side: str = ""


@dataclass
class Problem:
    """Everything the placer needs; plain data so it can be sent to worker processes."""
    width: float
    height: float
    footprints: dict[str, str]  # ref -> footprint
    nets: dict[str, list[tuple[str, str]]]  # without ground
    intent: Intent
    sides: dict[str, str] = field(default_factory=dict)  # parts whose side the user fixed


class _Part:
    __slots__ = ("ref", "fp", "pads", "body", "keep", "area", "edge", "nets", "near", "apart")

    def __init__(self, ref, fp):
        self.ref, self.fp = ref, fp
        first = {}
        for p in fp.pads:
            first.setdefault(p.num, []).append(p)
        self.pads = {rot: {n: [turn(p.x, p.y, rot) for p in ps] for n, ps in first.items()} for rot in (0, 90, 180, 270)}
        g = GAP / 2
        self.body = {rot: [(r[0] - g, r[1] - g, r[2] + g, r[3] + g) for r in (turn_rect(b, rot) for b in fp.body)] for rot in (0, 90, 180, 270)}
        self.area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in fp.body)
        self.edge = None
        self.nets, self.near, self.apart = [], [], []


W_OVER, W_OUT, W_WIRE, W_NEAR, W_APART, W_SIDE = 30.0, 60.0, 0.35, 1.0, 1.2, 12.0


class Placer:
    def __init__(self, pr: Problem, seed: int):
        self.pr, self.rnd = pr, random.Random(seed)
        self.parts = [_Part(r, geometry.load(f)) for r, f in pr.footprints.items()]
        self.ix = {p.ref: i for i, p in enumerate(self.parts)}
        it = pr.intent
        self.net_pins = []
        for n, pins in pr.nets.items():
            k = len(self.net_pins)
            refs = sorted({r for r, _ in pins})
            if len(refs) < 2:
                continue
            self.net_pins.append((it.weights.get(n, 1.0) * W_WIRE, [(self.ix[r], num) for r, num in pins]))
            for r in refs:
                self.parts[self.ix[r]].nets.append(k)
        self.near = [(self.ix[c.a[0]], c.a[1], self.ix[c.b[0]], c.b[1], c.limit, c.weight * W_NEAR) for c in it.near]
        for k, (a, _, b, *_r) in enumerate(self.near):
            self.parts[a].near.append(k)
            self.parts[b].near.append(k)
        self.apart = [(self.ix[a], self.ix[b], d) for a, b, d in it.apart]
        for k, (a, b, _) in enumerate(self.apart):
            self.parts[a].apart.append(k)
            self.parts[b].apart.append(k)
        for r, (face, dist) in it.edge.items():
            self.parts[self.ix[r]].edge = (FACING[face], dist)
        self.spots: list[Spot] = [self._start(p) for p in self.parts]

    # -- geometry ------------------------------------------------------------
    def _edge_spot(self, p: _Part, side: str, t: float) -> Spot:
        (fx, fy), dist = p.edge
        want = SIDES[side]
        rot = next(r for r in (0, 90, 180, 270) if turn(fx, fy, r) == want)
        w, h = self.pr.width, self.pr.height
        boxes = [turn_rect(b, rot) for b in p.fp.body]
        # keep the part's body between the corners
        if want[0]:
            lo, hi = -min(b[1] for b in boxes if True), h - max(b[3] for b in boxes)
            if hi < lo:  # antenna clearance may reach past the corners, the module itself may not
                core = boxes[-1]
                lo, hi = -core[1], h - core[3]
            y = lo + t * (hi - lo) if hi > lo else h / 2
            return Spot(w - dist if want[0] > 0 else dist, y, rot, side)
        lo, hi = -min(b[0] for b in boxes), w - max(b[2] for b in boxes)
        if hi < lo:
            core = boxes[-1]
            lo, hi = -core[0], w - core[2]
        x = lo + t * (hi - lo) if hi > lo else w / 2
        return Spot(x, h - dist if want[1] > 0 else dist, rot, side)

    def _start(self, p: _Part) -> Spot:
        if p.edge:
            side = self.pr.sides.get(p.ref) or self.rnd.choice(list(SIDES))
            return self._edge_spot(p, side, self.rnd.random())
        return Spot(self.rnd.uniform(0.15, 0.85) * self.pr.width, self.rnd.uniform(0.15, 0.85) * self.pr.height, self.rnd.choice((0, 90, 180, 270)))

    def _rects(self, i: int) -> list[Rect]:
        s = self.spots[i]
        return [(a + s.x, b + s.y, c + s.x, d + s.y) for a, b, c, d in self.parts[i].body[s.rot]]

    def _pad(self, i: int, num: str, to: tuple[float, float] | None = None) -> tuple[float, float]:
        s = self.spots[i]
        ps = self.parts[i].pads[s.rot][num]
        if len(ps) == 1 or to is None:
            return ps[0][0] + s.x, ps[0][1] + s.y
        x, y = min(ps, key=lambda q: (q[0] + s.x - to[0]) ** 2 + (q[1] + s.y - to[1]) ** 2)
        return x + s.x, y + s.y

    # -- cost ------------------------------------------------------------------
    def _overlap(self, i: int) -> float:
        mine, total = self.rects[i], 0.0
        x0, y0 = min(r[0] for r in mine), min(r[1] for r in mine)
        x1, y1 = max(r[2] for r in mine), max(r[3] for r in mine)
        for j, other in enumerate(self.rects):
            o = other[0]
            if j == i or len(other) == 1 and (o[0] >= x1 or o[2] <= x0 or o[1] >= y1 or o[3] <= y0):
                continue
            for a in mine:
                for b in other:
                    w = min(a[2], b[2]) - max(a[0], b[0])
                    if w > 0:
                        h = min(a[3], b[3]) - max(a[1], b[1])
                        if h > 0:
                            total += w * h + 0.3 * min(w, h)
        return total

    def _outside(self, i: int) -> float:
        if self.parts[i].edge:
            return 0.0
        w, h, m, t = self.pr.width, self.pr.height, 0.4, 0.0
        for a in self.rects[i]:
            t += max(0, m - a[0]) + max(0, m - a[1]) + max(0, a[2] - w + m) + max(0, a[3] - h + m)
        return t

    def _net(self, k: int) -> float:
        w, pins = self.net_pins[k]
        xs, ys = [], []
        for i, num in pins:
            x, y = self._pad(i, num)
            xs.append(x)
            ys.append(y)
        return w * (max(xs) - min(xs) + max(ys) - min(ys))

    def _near(self, k: int) -> float:
        a, pa, b, pb, limit, w = self.near[k]
        p = self._pad(a, pa)
        q = self._pad(b, pb, p)
        d = math.hypot(p[0] - q[0], p[1] - q[1])
        return w * (0.25 * d + (4 * (d - limit) if d > limit else 0))

    def _apart(self, k: int) -> float:
        a, b, want = self.apart[k]
        # The last rectangle is the body itself; an antenna clearance comes before it.
        p, q = self.rects[a][-1], self.rects[b][-1]
        d = math.hypot(max(0.0, p[0] - q[2], q[0] - p[2]), max(0.0, p[1] - q[3], q[1] - p[3]))
        return W_APART * max(0.0, want - d)

    def _side(self, i: int) -> float:
        """How far a part strays from the quarter of the board it was asked to be in."""
        p = self.parts[i]
        want = None if p.edge else self.pr.sides.get(p.ref)
        if not want:
            return 0.0
        x0, y0, x1, y1 = self.rects[i][-1]
        x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, self.pr.width, self.pr.height
        return W_SIDE * max(0.0, {"left": x - w / 4, "right": 0.75 * w - x, "top": y - h / 4, "bottom": 0.75 * h - y}[want])

    def _local(self, i: int) -> float:
        p = self.parts[i]
        return (W_OVER * self._overlap(i) + W_OUT * self._outside(i) + sum(map(self._net, p.nets)) + sum(map(self._near, p.near)) + sum(map(self._apart, p.apart)) + self._side(i))

    def total(self) -> float:
        self.rects = [self._rects(i) for i in range(len(self.parts))]
        n = range(len(self.parts))
        return (W_OVER * sum(map(self._overlap, n)) / 2 + W_OUT * sum(map(self._outside, n)) + sum(map(self._net, range(len(self.net_pins))))
                + sum(map(self._near, range(len(self.near)))) + sum(map(self._apart, range(len(self.apart)))) + sum(map(self._side, n)))

    def overlap(self) -> float:
        n = range(len(self.parts))
        return sum(map(self._overlap, n)) / 2 + sum(map(self._outside, n))

    # -- moves --------------------------------------------------------------------
    def _propose(self, i: int, reach: float) -> Spot:
        p, s, r = self.parts[i], self.spots[i], self.rnd
        if p.edge:
            side = s.side
            if r.random() < 0.25 and p.ref not in self.pr.sides:
                return self._edge_spot(p, r.choice(list(SIDES)), r.random())
            along = r.gauss(0, reach)
            t = self._edge_spot(p, side, 0.0), self._edge_spot(p, side, 1.0)
            if SIDES[side][0]:
                return Spot(s.x, min(max(s.y + along, t[0].y), t[1].y), s.rot, side)
            return Spot(min(max(s.x + along, t[0].x), t[1].x), s.y, s.rot, side)
        k = r.random()
        if k < 0.2:
            return Spot(s.x, s.y, (s.rot + r.choice((90, 180, 270))) % 360)
        if k < 0.35 and p.near:  # jump next to the part it belongs with
            a, pa, b, pb, limit, _ = self.near[r.choice(p.near)]
            if a == i:
                q = self._pad(b, pb)
                rot = r.choice((0, 90, 180, 270))
                ox, oy = p.pads[rot][pa][0]
                ang, d = r.uniform(0, 2 * math.pi), r.uniform(1.0, limit + 1)
                return Spot(q[0] + d * math.cos(ang) - ox, q[1] + d * math.sin(ang) - oy, rot)
        return Spot(s.x + r.gauss(0, reach), s.y + r.gauss(0, reach), s.rot)

    def _satellites(self, i: int) -> list[int]:
        """Small parts tied to this one; they travel with it."""
        return [a for k in self.parts[i].near for a, _, b, *_r in [self.near[k]] if b == i and a != i and not self.parts[a].edge and self.parts[a].area < self.parts[i].area]

    def run(self, steps: int) -> float:
        r = self.rnd
        cost = self.total()
        movable = [i for i, p in enumerate(self.parts)]
        span = max(self.pr.width, self.pr.height)
        t0, t1 = 40.0, 0.05
        for k in range(steps):
            f = k / steps
            temp = t0 * (t1 / t0) ** f
            reach = max(0.25, span * 0.35 * (1 - f) ** 1.5)
            i = r.choice(movable)
            group = [i]
            if r.random() < 0.3:
                group += dict.fromkeys(self._satellites(i))
            old = [(j, self.spots[j], self.rects[j]) for j in group]
            before = sum(self._local(j) for j in group)
            new = self._propose(i, reach)
            dx, dy = new.x - self.spots[i].x, new.y - self.spots[i].y
            turned = new.rot != self.spots[i].rot
            for j in group[1:]:
                s = self.spots[j]
                if turned:  # carry the group round with the main part
                    q = (new.rot - self.spots[i].rot) % 360
                    ox, oy = turn(s.x - self.spots[i].x, s.y - self.spots[i].y, q)
                    self.spots[j] = Spot(new.x + ox, new.y + oy, (s.rot + q) % 360)
                else:
                    self.spots[j] = Spot(s.x + dx, s.y + dy, s.rot)
            self.spots[i] = new
            for j in group:
                self.rects[j] = self._rects(j)
            diff = sum(self._local(j) for j in group) - before
            if diff <= 0 or r.random() < math.exp(-diff / temp):
                cost += diff
            else:
                for j, s, q in old:
                    self.spots[j], self.rects[j] = s, q
        return self.settle()

    def settle(self) -> float:
        """Snap to the grid, then only accept improvements until nothing overlaps."""
        for s in self.spots:
            s.x, s.y = round(s.x / GRID) * GRID, round(s.y / GRID) * GRID
        cost = self.total()
        r = self.rnd
        idle = 0
        for _ in range(30000):
            i = r.randrange(len(self.parts))
            old, rect = self.spots[i], self.rects[i]
            before = self._local(i)
            new = self._propose(i, 0.8 if idle < 3000 else 2.5)
            new = Spot(round(new.x / GRID) * GRID, round(new.y / GRID) * GRID, new.rot, new.side)
            self.spots[i], self.rects[i] = new, None
            self.rects[i] = self._rects(i)
            if self._local(i) < before - 1e-9:
                idle = 0
            else:
                self.spots[i], self.rects[i] = old, rect
                idle += 1
                if idle > 6000 and self.overlap() < 1e-6:
                    break
        return self.total()


@dataclass
class Placement:
    seed: int
    cost: float
    clear: bool  # nothing overlaps or sticks out
    spots: dict[str, Spot]


def place(pr: Problem, seed: int, steps: int = 40000) -> Placement:
    p = Placer(pr, seed)
    cost = p.run(steps)
    return Placement(seed, cost, p.overlap() < 1e-6, {q.ref: Spot(round(s.x, 3), round(s.y, 3), s.rot, s.side) for q, s in zip(p.parts, p.spots)})


def board_size(footprints: dict[str, str], edge: dict[str, tuple[str, float]], fill: float = 0.46) -> tuple[float, float]:
    """A sensible outline when the user gives none: courtyard area over fill, about 3:2, whole millimetres."""
    area, need = 0.0, [20.0, 15.0]
    for r, f in footprints.items():
        fp = geometry.load(f)
        core = fp.body[-1]
        for b in fp.body:
            x0, y0, x1, y1 = b
            if r in edge and b is not core:  # antenna clearance: only the part that lies on the board counts
                (fx, fy), dist = FACING[edge[r][0]], edge[r][1]
                x0, x1 = (max(x0, -dist), x1) if fx < 0 else (x0, min(x1, dist)) if fx > 0 else (x0, x1)
                y0, y1 = (max(y0, -dist), y1) if fy < 0 else (y0, min(y1, dist)) if fy > 0 else (y0, y1)
            area += max(0, x1 - x0) * max(0, y1 - y0)
        w, h = core[2] - core[0], core[3] - core[1]
        if r in edge:
            need = [max(need[0], max(w, h) + 4), max(need[1], min(w, h) + 4)]
    w = max(need[0], math.sqrt(area / fill * 1.5))
    h = max(need[1], area / fill / w)
    return math.ceil(w), math.ceil(h)
