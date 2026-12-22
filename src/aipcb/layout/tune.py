"""Fine tuning of a finished board: one change at a time, kept only when it is measurably better.

Two sources of changes share one executor. The plain tuner re-routes the worst nets by
itself; the model looks at pictures and proposes changes. Neither can make a board worse:
a change that breaks a rule or does not improve the score is undone.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import LineString, Point as ShapelyPoint, Polygon

from .. import kicad
from ..board import BoardSpec
from ..design.compose import GND
from ..design.rules import Board, Finding, match_caps
from ..llm.client import Client, LLMError
from ..pipeline import GateFailed, Run
from ..project import CLASSES
from . import geometry, picture, rules
from .router import LAYERS, Route, Router, bridges


@dataclass
class State:
    dump: dict
    findings: list[Finding]
    score: dict

    @property
    def rank(self) -> tuple:
        return self.score["errors"], self.score["warnings"], self.score["cost"]


@dataclass
class Step:
    source: str
    what: str
    kept: bool
    note: str
    before: float
    after: float | None = None


@dataclass
class Workbench:
    """A board on disk that can be changed, measured and put back."""
    b: Board
    run: Run
    width: float
    height: float
    state: State | None = None
    steps: list[Step] = field(default_factory=list)
    stuck: list[tuple[str, str]] = field(default_factory=list)  # ground pads the last change walled in
    hidden: list[str] | None = None  # references without silkscreen space, once a move has rearranged them

    def __post_init__(self):
        self.geo = {"pcb": str(self.run.pcb)}
        self.saved = self.run.work / "best.kicad_pcb"
        self.state = self.measure()
        shutil.copy2(self.run.pcb, self.saved)

    def measure(self) -> State:
        """Raises GateFailed when the board breaks a rule."""
        self.run.gates.clear()
        self.run.waived.clear()
        self.run.check_board()
        dump = kicad.worker("dump", self.geo, self.run.work)
        l = rules.Layout(self.b, dump, self.width, self.height)
        found = rules.check(l)
        return State(dump, found, rules.score(l, found))

    def attempt(self, source: str, what: str, ops: list[dict] | None, reason: str = "") -> bool:
        before = self.state.score["cost"]
        self.stuck = []
        if not ops:
            self.steps.append(Step(source, what, False, reason or "no legal route found", before))
            return False
        try:
            done = kicad.worker("edit", self.geo | {"ops": ops}, self.run.work)
            try:
                new = self.measure()
            except GateFailed:  # the change may have cut the ground pour or blocked a thermal spoke; the first pass mends these too
                from .run import mend_spokes
                now = kicad.worker("dump", self.geo, self.run.work)
                gone, lost = [], []
                prune(now, sorted({t["net"] for t in now["tracks"]} - {GND}), gone, lost)
                mend = [{"op": "delete_track", "net": t["net"], "layer": t["layer"], "a": t["a"], "b": t["b"]} for t in gone] + [{"op": "delete_via", "net": v["net"], "x": v["x"], "y": v["y"]} for v in lost]
                mend += split_at_joints(dict(now, tracks=[t for t in now["tracks"] if t not in gone]))
                if mend := mend + bridges(now, self.width, self.height, stuck=self.stuck):
                    kicad.worker("edit", self.geo | {"ops": mend}, self.run.work)
                mend_spokes(self.run, self.geo)
                new = self.measure()
        except (GateFailed, kicad.ToolError) as e:
            self._undo()
            self.steps.append(Step(source, what, False, f"broke a rule: {str(e)[:300]}", before))
            return False
        if new.rank < self.state.rank:
            self.state = new
            self.hidden = done.get("hidden_references", self.hidden)
            shutil.copy2(self.run.pcb, self.saved)
            self.steps.append(Step(source, what, True, "better", before, new.score["cost"]))
            return True
        self._undo()
        self.steps.append(Step(source, what, False, f"not better: errors {new.score['errors']}, warnings {new.score['warnings']}, cost {new.score['cost']:g}", before, new.score["cost"]))
        return False

    def centre(self, ref: str) -> tuple[float, float]:
        q = self.outline(ref)
        return (min(r[0] for r in q) + max(r[2] for r in q)) / 2, (min(r[1] for r in q) + max(r[3] for r in q)) / 2

    def twice(self, once) -> bool:
        """Try a change; when it walls in ground pads, try again with those pads tied down first."""
        if once(()):
            return True
        if self.stuck and self.steps[-1].after is None:
            guard = list(dict.fromkeys(self.stuck))
            self.steps.pop()
            return once(guard)
        return False

    def shift(self, source: str, what: str, ref: str, cx: float, cy: float, rot: int) -> bool:
        return self.twice(lambda guard: self._shift(source, what, ref, cx, cy, rot, guard))

    def _shift(self, source: str, what: str, ref: str, cx: float, cy: float, rot: int, guard=()) -> bool:
        """Move a part, and with it the capacitors that must stay beside it. Judged as one change."""
        whole = self.state
        x0, y0 = self.centre(ref)
        follow = [q for q, chip, *_ in match_caps(self.b)[0] if chip == ref]
        jobs = [(ref, cx, cy, rot)] + [(q, self.centre(q)[0] + cx - x0, self.centre(q)[1] + cy - y0, whole.dump["parts"][q]["rot"]) for q in follow]
        try:
            for k, job in enumerate(jobs):
                ops, why = self.relocate(*job, guard=guard)
                if k == len(jobs) - 1 or not ops:
                    if not ops and k:
                        self._undo()
                    kept = self.attempt(source, f"{what}, {why}" if ops else what, ops, why)
                    if not kept:
                        self.state = whole
                    return kept
                kicad.worker("edit", self.geo | {"ops": ops}, self.run.work)
                self.state = replace(whole, dump=kicad.worker("dump", self.geo, self.run.work))
        except kicad.ToolError as e:
            self._undo()
            self.state = whole
            self.steps.append(Step(source, what, False, str(e)[:300], whole.score["cost"]))
        return False

    def _undo(self) -> None:
        shutil.copy2(self.saved, self.run.pcb)

    # -- changes ----------------------------------------------------------------------
    def width_of(self, net: str) -> float:
        return CLASSES[next(n.cls for n in self.b.circuit.nets if n.name == net)]["track_width"]

    def reroute(self, dump: dict, net: str, points=(), avoid=(), back_cost: float = 1.0, via_cost: float = 4.0, guard=()) -> list[dict] | None:
        """Take a net's tracks out and lay it again through the given points."""
        base = dict(dump, tracks=[t for t in dump["tracks"] if t["net"] != net or t["locked"]], vias=[v for v in dump["vias"] if v["net"] != net or v.get("locked")])
        r = Router(base, self.width, self.height)
        first = self.secure(r, guard)
        got = connect(r, net, self.width_of(net), points, avoid, back_cost, via_cost)
        return None if got is None else [{"op": "clear_net", "net": net}] + first + got.ops()

    def secure(self, r: Router, guard) -> list[dict]:
        """Tie ground pads down with a track of their own before other nets are laid round them."""
        ops = []
        for ref, num in guard:
            pad = [p for p in r.d["pads"] if p["ref"] == ref and p["num"] == num and p["net"] == GND]
            goals = [v | {"layers": list(LAYERS)} for v in r.d["vias"] if v["net"] == GND] + [p for p in r.d["pads"] if p["net"] == GND and p["hole"]]
            got = r.route(GND, pad, goals, 0.2, via_cost=2.0) if pad and goals else None
            if got:
                r.d["tracks"] = r.d["tracks"] + [dict(t, locked=False) for t in got.tracks]
                r.d["vias"] = r.d["vias"] + got.vias
                ops += got.ops()
        return ops

    def outline(self, ref: str, x: float | None = None, y: float | None = None, rot: int | None = None) -> list[tuple]:
        """Body rectangles of a part where it is, or where it would be."""
        at = self.state.dump["parts"][ref]
        x, y, rot = at["x"] if x is None else x, at["y"] if y is None else y, at["rot"] if rot is None else rot
        fp = geometry.load(next(c.footprint for c in self.b.circuit.components if c.ref == ref))
        return [(x + a, y + b, x + c, y + d) for a, b, c, d in (geometry.turn_rect(q, rot) for q in fp.body)]

    def settle(self, ref: str, cx: float, cy: float, rot: int, reach: float = 3.0) -> tuple[float, float] | None:
        """The origin nearest to the wanted body centre where the part fits."""
        box = self.outline(ref, 0, 0, rot)
        mx, my = (min(r[0] for r in box) + max(r[2] for r in box)) / 2, (min(r[1] for r in box) + max(r[3] for r in box)) / 2
        others = [r for c in self.b.circuit.components if c.ref != ref for r in self.outline(c.ref)]
        fp, now = geometry.load(next(c.footprint for c in self.b.circuit.components if c.ref == ref)), self.state.dump["parts"][ref]
        own = [tuple(v + o for v, o in zip(geometry.turn_rect(q, now["rot"]), (now["x"], now["y"]) * 2)) for q in fp.keepout]
        zones = [Polygon(k["poly"]).bounds for k in self.state.dump["keepouts"]]
        others += [z for z in zones if not any(max(abs(a - b) for a, b in zip(z, q)) < 0.05 for q in own)]
        n = int(reach / 0.1)
        for i, j in sorted(((i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if i * i + j * j <= n * n), key=lambda q: (q[0] ** 2 + q[1] ** 2, q)):
            x, y = round(cx - mx + i * 0.1, 2), round(cy - my + j * 0.1, 2)
            here = [(a + x, b + y, c + x, d + y) for a, b, c, d in box]
            if all(a >= 0.3 and b >= 0.3 and c <= self.width - 0.3 and d <= self.height - 0.3 for a, b, c, d in here) and not any(
                    a < g + 0.02 and e < c + 0.02 and b < h + 0.02 and f < d + 0.02 for a, b, c, d in here for e, f, g, h in others):
                return x, y
        return None

    def relocate(self, ref: str, cx: float, cy: float, rot: int, guard=()) -> tuple[list[dict] | None, str]:
        """Move a part to the nearest free place around a body centre and lay every net it touches again."""
        part = next((c for c in self.b.circuit.components if c.ref == ref), None)
        if part is None:
            return None, f"there is no part {ref}"
        fp = geometry.load(part.footprint)
        pads = [p for p in self.state.dump["pads"] if p["ref"] == ref]
        spot = self.settle(ref, cx, cy, rot)
        if spot is None:
            return None, f"no free place for {ref} within 3 mm of ({cx}, {cy}) at {rot} degrees"
        x, y = spot
        d = json.loads(json.dumps(self.state.dump))
        nets = sorted({p["net"] for p in pads if p["net"] and p["net"] != GND and not p["net"].startswith("unconnected-")})
        touches = lambda t, ps: any(Polygon(p["poly"]).distance(LineString([t["a"], t["b"]])) < 0.01 for p in ps if t["layer"] in p["layers"] and t["net"] == p["net"])
        held = [t for t in d["tracks"] if t["locked"] and touches(t, pads)]
        others = [p for p in d["pads"] if p["ref"] != ref]
        if any(touches(t, others) or math.dist(t["a"], t["b"]) > 1.0 for t in held):
            return None, f"{ref} is held by a locked critical track"
        # What is left are the short ways out of the part's own no-copper area. They are made anew where it goes.
        # Ground stubs that end on the part go with it; the pour picks the pads up again.
        shapes = [Polygon(p["poly"]).buffer(0.2) for p in pads]
        stubs = [t for t in d["tracks"] if t["net"] == GND and not t["locked"] and any(s.contains(ShapelyPoint(e)) for s in shapes for e in (t["a"], t["b"]))]
        place = {}
        for p in fp.pads:
            px, py = geometry.turn(p.x, p.y, rot)
            x0, y0, x1, y1 = geometry.turn_rect((p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2), rot)
            place.setdefault(p.num, []).append((x + px, y + py, [[x + x0, y + y0], [x + x1, y + y0], [x + x1, y + y1], [x + x0, y + y1]]))
        for p in d["pads"]:
            if p["ref"] == ref:
                p["x"], p["y"], p["poly"] = place[p["num"]].pop(0)
        d["tracks"] = [t for t in d["tracks"] if t not in held]
        out_ways = []
        if fp.keepout:
            old = self.state.dump["parts"][ref]
            was = [tuple(v + o for v, o in zip(geometry.turn_rect(q, old["rot"]), (old["x"], old["y"]) * 2)) for q in fp.keepout]
            own = [k for k in d["keepouts"] if any(max(abs(a - b) for a, b in zip(Polygon(k["poly"]).bounds, q)) < 0.05 for q in was)]
            if len(own) != len(fp.keepout):
                return None, f"the no-copper area of {ref} was not recognised"
            d["keepouts"] = [k for k in d["keepouts"] if k not in own]
            carry = lambda px, py: [v + o for v, o in zip(geometry.turn(px - old["x"], py - old["y"], (rot - old["rot"]) % 360), (x, y))]
            mine = [{"layers": k["layers"], "poly": [carry(*q) for q in k["poly"]]} for k in own]
            from .run import escapes
            out_ways = escapes({"keepouts": mine, "pads": [p for p in d["pads"] if p["ref"] == ref]})
            d["keepouts"] += mine
        # Copper of other nets under the new pads, ways out and no-copper areas has to give way too.
        dead_vias, pushed = [], set()
        claims = [q for q in d["pads"] if q["ref"] == ref]
        claims += [{"net": t["net"], "layers": [t["layer"]], "poly": list(LineString([t["a"], t["b"]]).buffer(t["w"] / 2).exterior.coords)} for t in out_ways]
        claims += [{"net": None, "layers": k["layers"], "poly": k["poly"]} for k in (mine if fp.keepout else [])]
        for p in claims:
            pad = Polygon(p["poly"])
            for q in d["pads"]:
                if q["ref"] != ref and q["net"] != p["net"] and set(q["layers"]) & set(p["layers"]) and pad.distance(Polygon(q["poly"])) < 0.15:
                    return None, f"{ref} would touch a pad of {q['ref']}"
            for t in d["tracks"]:
                if t["net"] != p["net"] and t["layer"] in p["layers"] and pad.distance(LineString([t["a"], t["b"]])) < t["w"] / 2 + 0.16:
                    if t["locked"]:
                        return None, f"{ref} would cover a locked track of {t['net']}"
                    if t["net"] == GND:
                        stubs.append(t)
                    else:
                        pushed.add(t["net"])
            for v in d["vias"]:
                if v["net"] != p["net"] and pad.distance(ShapelyPoint(v["x"], v["y"])) < max(v["d"] / 2 + 0.16, v["hole"] / 2 + 0.26):
                    if v["net"] == GND:
                        dead_vias.append(v)
                    else:
                        pushed.add(v["net"])
        nets = sorted({*nets, *pushed})
        prune(d, [GND], stubs, dead_vias)
        fresh = [Polygon(p["poly"]) for p in d["pads"] if p["ref"] == ref]
        move = [{"op": "move", "ref": ref, "x": x, "y": y, "rot": rot}, {"op": "silkscreen", "width": self.width, "height": self.height}]
        pins = lambda n: sum(p["net"] == n for p in d["pads"])
        span = lambda n: rules.spread([(p["x"], p["y"]) for p in d["pads"] if p["net"] == n])
        stuck = ""
        for whole in (False, True):  # first only the branches that led to the part, then the nets entirely
            if whole:
                gone = [t for t in d["tracks"] if t["net"] in nets and not t["locked"]]
                lost = [v for v in d["vias"] if v["net"] in nets]
            else:
                hit = lambda t: any(t["layer"] in q["layers"] and q["net"] == t["net"] and Polygon(q["poly"]).distance(LineString([t["a"], t["b"]])) < 0.01 for q in pads) or (
                    t["net"] in pushed and any(g.distance(LineString([t["a"], t["b"]])) < t["w"] / 2 + 0.16 for g in fresh))
                gone = [t for t in d["tracks"] if t["net"] in nets and not t["locked"] and hit(t)]
                lost = [v for v in d["vias"] if v["net"] in pushed and any(g.distance(ShapelyPoint(v["x"], v["y"])) < max(v["d"] / 2 + 0.16, v["hole"] / 2 + 0.26) for g in fresh)]
                prune(d, nets, gone, lost)
            base = dict(d, tracks=[t for t in d["tracks"] if t not in gone and t not in stubs] + [{k: t[k] for k in ("net", "layer", "a", "b", "w", "locked")} for t in out_ways], vias=[v for v in d["vias"] if v not in lost and v not in dead_vias])
            best: tuple[float, list[dict]] | None = None
            for order in (sorted(nets, key=span), sorted(nets, key=pins), sorted(nets, key=pins, reverse=True)):
                r = Router(dict(base, tracks=list(base["tracks"]), vias=list(base["vias"])), self.width, self.height)
                laid, cost = self.secure(r, guard), 0.0
                for n in order:
                    got = connect(r, n, self.width_of(n))
                    if got is None:
                        stuck = n
                        break
                    laid += got.ops()
                    cost += got.length + 4 * len(got.vias)
                else:
                    if best is None or cost < best[0]:
                        best = cost, laid
            if best:
                out = [{"op": "delete_track", "net": t["net"], "layer": t["layer"], "a": t["a"], "b": t["b"]} for t in gone + stubs + held]
                out += [{"op": "delete_via", "net": v["net"], "x": v["x"], "y": v["y"]} for v in lost + dead_vias]
                return out + move + out_ways + best[1], f"placed at ({x}, {y})"
        return None, f"{stuck} could not be laid again with {ref} there"


def split_at_joints(d: dict) -> list[dict]:
    """Where a track ends on the middle of another one, cut that one in two. KiCad takes the end for a loose one otherwise."""
    ops = []
    ends = [(t["net"], t["layer"], tuple(e)) for t in d["tracks"] for e in (t["a"], t["b"])]
    for t in d["tracks"]:
        line = LineString([t["a"], t["b"]])
        cuts = {e for n, l, e in ends if n == t["net"] and l == t["layer"] and math.dist(e, t["a"]) > 0.02 and math.dist(e, t["b"]) > 0.02 and line.distance(ShapelyPoint(e)) < 0.005}
        if cuts and not t["locked"]:
            stops = [tuple(t["a"]), *sorted(cuts, key=lambda e: math.dist(e, t["a"])), tuple(t["b"])]
            ops.append({"op": "delete_track", "net": t["net"], "layer": t["layer"], "a": t["a"], "b": t["b"]})
            ops += [{"op": "track", "net": t["net"], "layer": t["layer"], "a": list(p), "b": list(q), "w": t["w"], "locked": False} for p, q in zip(stops, stops[1:])]
    return ops


def prune(d: dict, nets: list[str], gone: list[dict], lost: list[dict]) -> None:
    """Add to gone and lost everything left hanging once they are removed: back to the next pad or junction."""
    for n in nets:
        pads = [(p["layers"], Polygon(p["poly"])) for p in d["pads"] if p["net"] == n]
        ts = [t for t in d["tracks"] if t["net"] == n and t not in gone]
        vs = [v for v in d["vias"] if v["net"] == n and v not in lost]
        for t in list(ts):  # a piece lying entirely on a longer track counts as a loose end
            if not t["locked"] and any(o["layer"] == t["layer"] and math.dist(o["a"], o["b"]) > math.dist(t["a"], t["b"]) + 1e-3
                                       and all(LineString([o["a"], o["b"]]).distance(ShapelyPoint(e)) < 0.005 for e in (t["a"], t["b"])) for o in ts):
                ts.remove(t)
                gone.append(t)
        again = True
        while again:
            again = False
            for t in [t for t in ts if not t["locked"]]:
                for e in (t["a"], t["b"]):
                    q = ShapelyPoint(e)
                    if not (any(t["layer"] in l and g.distance(q) < 0.01 for l, g in pads) or any(math.dist(e, (v["x"], v["y"])) < v["d"] / 2 for v in vs)
                            or any(o is not t and o["layer"] == t["layer"] and LineString([o["a"], o["b"]]).distance(q) < o["w"] / 2 for o in ts)):
                        ts.remove(t)
                        gone.append(t)
                        again = True
                        break
            for v in list(vs) if n != GND else ():  # ground vias also join the pours
                q = ShapelyPoint(v["x"], v["y"])
                on = {t["layer"] for t in ts if LineString([t["a"], t["b"]]).distance(q) < v["d"] / 2} | {l for ls, g in pads if g.distance(q) < 0.01 for l in ls}
                if len(on) < 2:
                    vs.remove(v)
                    lost.append(v)
                    again = True


def connect(r: Router, net: str, width: float, points=(), avoid=(), back_cost: float = 1.0, via_cost: float = 4.0) -> Route | None:
    """Join all pads of a net into one tree, nearest first, passing through any given points."""
    todo = [p for p in r.d["pads"] if p["net"] == net]
    have = [t for t in r.d["tracks"] if t["net"] == net]
    kept_vias = [v for v in r.d["vias"] if v["net"] == net]
    if len(todo) < 2:
        return Route()
    marks = [{"x": min(max(x, 0.6), r.w - 0.6), "y": min(max(y, 0.6), r.h - 0.6), "layers": list(LAYERS)} for x, y in points]
    out = Route()
    tree = [todo.pop(0)]
    laid: list[dict] = []
    last: list[dict] | None = None
    queue = marks

    def along(tracks):
        pts = []
        for t in tracks:
            if t.get("locked"):  # often narrow and close to a no-copper area: join only at the end away from the pad
                pts += [{"x": e[0], "y": e[1], "layers": [t["layer"]], "d": 0} for e in (t["a"], t["b"]) if all(math.dist(e, (p["x"], p["y"])) > 0.05 for p in r.d["pads"] if p["net"] == net)]
                continue
            n = max(1, int(math.dist(t["a"], t["b"]) / r.step))
            step = [(t["a"][0] + (t["b"][0] - t["a"][0]) * k / n, t["a"][1] + (t["b"][1] - t["a"][1]) * k / n) for k in range(n + 1)]
            # A track that starts beside a via instead of in its middle is a fault; the via itself is offered separately.
            pts += [{"x": x, "y": y, "layers": [t["layer"]]} for x, y in step if not any(math.dist((x, y), (v["x"], v["y"])) < v["d"] / 2 + 0.05 for v in r.d["vias"] if v["net"] == net)]
        return pts

    def absorb():  # pads already joined through kept tracks
        moved = True
        while moved:
            moved = False
            for t in list(have):
                if any(math.dist((q["x"], q["y"]), e) < 0.2 and t["layer"] in q["layers"] for q in tree for e in (t["a"], t["b"])):
                    have.remove(t)
                    laid.append(t)
                    tree.extend(along([t]))
                    moved = True
            for v in list(kept_vias):
                if any(LineString([t["a"], t["b"]]).distance(ShapelyPoint(v["x"], v["y"])) < 0.05 for t in laid) or any(math.dist((q["x"], q["y"]), (v["x"], v["y"])) < 0.2 for q in tree):
                    kept_vias.remove(v)
                    tree.append(v | {"layers": list(LAYERS)})
                    moved = True
            for p in list(todo):
                if any(math.dist((q["x"], q["y"]), (p["x"], p["y"])) < 0.2 and set(q["layers"]) & set(p["layers"]) for q in tree):
                    todo.remove(p)
                    tree.append(p)
                    moved = True
    def reach(goal):
        got, left, more = [goal], have + kept_vias, True
        at = [(goal["x"], goal["y"], goal["layers"])]
        while more:
            more = False
            for x in list(left):
                pts = along([x]) if "a" in x else [x | {"layers": list(LAYERS)}]
                ends = [(q["x"], q["y"], q["layers"]) for q in pts] + ([(*x["a"], [x["layer"]]), (*x["b"], [x["layer"]])] if "a" in x else [])
                if any(math.dist(g[:2], e[:2]) < 0.2 and set(g[2]) & set(e[2]) for g in at for e in ends):
                    left.remove(x)
                    at += ends
                    got += pts
                    more = True
        return got[1:]
    absorb()
    while queue or todo:
        passing = bool(queue)
        if queue:
            mark = queue.pop(0)
            goals = r.free_near(net, mark["x"], mark["y"], width, avoid)  # the point asked for may lie on something
            if not goals:
                continue
        else:
            goal = min(todo, key=lambda p: min(math.dist((p["x"], p["y"]), (q["x"], q["y"])) for q in last or tree))
            todo.remove(goal)
        ways = [] if passing else reach(goal)  # tracks and vias still joined to the pad serve as well as the pad
        # From a point on the way the track goes on from that point; starting elsewhere would leave a dead end there.
        got = r.route(net, last or tree, goals if passing else [goal] + ways, width, avoid=avoid, back_cost=back_cost, via_cost=via_cost)
        if got is None:
            return None
        r.d["tracks"] = r.d["tracks"] + [dict(t, locked=False) for t in got.tracks]
        r.d["vias"] = r.d["vias"] + got.vias
        last = [{"x": got.tracks[-1]["b"][0], "y": got.tracks[-1]["b"][1], "layers": [got.tracks[-1]["layer"]]}] if passing and got.tracks else last if passing else None
        laid += got.tracks
        out.tracks += got.tracks
        out.vias += got.vias
        out.length += got.length
        # A point passed on the way has copper only on the layer the track used, unlike a pad.
        tree += along(got.tracks) + ([] if passing else [goal]) + [{"x": v["x"], "y": v["y"], "layers": list(LAYERS)} for v in got.vias]
        absorb()
    return out


def net_table(w: Workbench) -> list[dict]:
    """Signal nets, worst first."""
    l = rules.Layout(w.b, w.state.dump, w.width, w.height)
    rows = []
    for n in w.b.nets:
        if n == GND or not l.tracks[n]:
            continue
        ideal = rules.spread([(p["x"], p["y"]) for p in l.d["pads"] if p["net"] == n])
        bad, _ = l.uncovered(n) if n not in w.b.volts else (0.0, 0)
        vias = sum(v["net"] == n for v in l.d["vias"])
        length = l.length(n)
        rows.append({"net": n, "length": round(length, 1), "shortest": round(ideal, 1), "vias": vias, "no_ground": round(bad, 1),
                     "cost": round(max(0, length - ideal) + 1.5 * vias + 0.6 * bad, 1), "locked": any(t["locked"] for t in l.tracks[n])})
    return sorted(rows, key=lambda r: -r["cost"])


TURN = ("Resistor_SMD", "Capacitor_SMD", "LED_SMD", "Diode_SMD", "Package_TO_SOT_SMD")  # small parts worth turning round


def plain(w: Workbench, nets: int = 10, seconds: float = 90, turning: float = 60) -> None:
    """Without a model: lay each of the worst nets again, then turn small parts round, and keep what helps."""
    reroutes(w, nets, seconds)
    turns(w, turning)
    warned(w, turning)


def warned(w: Workbench, seconds: float) -> None:
    """Shift the parts that warnings name, nearest places first, until the warning is gone."""
    end = time.perf_counter() + seconds
    kinds = {c.ref: c.footprint.split(":")[0] for c in w.b.circuit.components}
    small = lambda r: kinds.get(r) in TURN or (r in w.b.chips and w.b.chips[r].kind == "sensor")
    for f in list(w.state.findings):
        for ref in filter(small, f.refs):
            rot = w.state.dump["parts"][ref]["rot"]
            x, y = w.centre(ref)
            # Away from the other parts the warning names first, and far enough to matter.
            rest = [w.centre(r) for r in f.refs if r != ref]
            gain = lambda q: min((math.dist(q, r) for r in rest), default=0.0)
            around = [(x + far * math.cos(a * math.pi / 4), y + far * math.sin(a * math.pi / 4)) for far in (4.0, 6.0, 2.0) for a in range(8)]
            if rest:
                around.sort(key=lambda q: -gain(q))
            for cx, cy in around:
                if time.perf_counter() > end or f.message not in {g.message for g in w.state.findings}:
                    break
                if 1 < cx < w.width - 1 and 1 < cy < w.height - 1:
                    w.shift("plain", f"shift {ref} away ({f.rule})", ref, cx, cy, rot)


def turns(w: Workbench, seconds: float) -> None:
    """Turn small parts by 180 degrees where they stand, those on the worst nets first."""
    end = time.perf_counter() + seconds
    cost = {r["net"]: r["cost"] for r in net_table(w)}
    worst = lambda c: -sum(cost.get(n, 0) for n in {p["net"] for p in w.state.dump["pads"] if p["ref"] == c.ref})
    for c in sorted((c for c in w.b.circuit.components if c.footprint.split(":")[0] in TURN), key=lambda c: (worst(c), c.ref)):
        if time.perf_counter() > end:
            return
        x, y = w.centre(c.ref)
        rot = (w.state.dump["parts"][c.ref]["rot"] + 180) % 360

        def once(guard):
            ops, why = w.relocate(c.ref, x, y, rot, guard)
            return w.attempt("plain", f"turn {c.ref} round", ops, why)
        w.twice(once)


def reroutes(w: Workbench, nets: int, seconds: float) -> None:
    end = time.perf_counter() + seconds
    done: set[str] = set()
    while time.perf_counter() < end and len(done) < nets:
        row = next((r for r in net_table(w) if r["net"] not in done and r["cost"] > 2), None)
        if row is None:
            return
        done.add(row["net"])
        for back, via in ((1.6, 4.0), (1.0, 2.5)):
            if w.twice(lambda guard: w.attempt("plain", f"re-route {row['net']}", w.reroute(w.state.dump, row["net"], back_cost=back, via_cost=via, guard=guard))):
                break


# -- with a model -----------------------------------------------------------------------
class Point(BaseModel):
    x: float
    y: float


class Area(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class Change(BaseModel):
    problem: str = Field(description="what is wrong and where, one or two sentences")
    action: Literal["reroute", "move", "stop"]
    net: str | None = Field(description="for reroute")
    through: list[Point] = Field(description="for reroute: up to 4 points the track should pass, in order; may be empty")
    avoid: list[Area] = Field(description="for reroute: areas to stay out of; may be empty")
    side: Literal["front", "back", "any"]
    ref: str | None = Field(description="for move")
    x: float | None
    y: float | None
    rot: Literal[0, 90, 180, 270] | None


SYSTEM = """You improve a finished 2-layer circuit board one change at a time. Two pictures show the front and back copper in millimetres from the top-left corner, with a line every 5 mm. Ground copper is pale, ground pads and vias are grey, other pads are yellow.

You say what to change; a router works out the exact tracks. A change is kept only if every rule still holds and the score falls. The score counts, in this order: rule errors, warnings, then cost = extra track length in mm + 1.5 per signal via + 0.6 per mm of signal track with no ground on the other side.

Look for what a plain re-route cannot see: a part in the way of several nets, a part turned so that its connections cross, tracks that cut the ground plane in two, noisy tracks beside sensitive ones, a detour that one better corridor would remove. Prefer the change with the largest likely gain. Move small parts, not connectors or large chips. For a move, x and y are where the centre of the body should go; the program shifts it to the nearest free place within 3 mm, so pick a spot between the bodies listed. Rotation counts counter-clockwise. Keep capacitors within 3 mm of the pin they serve.

Do not repeat a change that was already tried. Choose stop when nothing worthwhile is left."""


def with_model(w: Workbench, client: Client, rounds: int = 12, patience: int = 4) -> str:
    """Returns why it ended."""
    fails = 0
    for _ in range(rounds):
        d, s = w.state.dump, w.state.score
        parts = []
        for c in w.b.circuit.components:
            ps = [p for p in d["pads"] if p["ref"] == c.ref]
            nets = sorted({p["net"] for p in ps if p["net"] and not p["net"].startswith("unconnected-")})
            q = w.outline(c.ref)
            x0, y0, x1, y1 = min(r[0] for r in q), min(r[1] for r in q), max(r[2] for r in q), max(r[3] for r in q)
            parts.append(f"{c.ref} {c.value}, body ({x0:.1f}, {y0:.1f}) to ({x1:.1f}, {y1:.1f}), rotation {d['parts'][c.ref]['rot']}: {', '.join(nets)[:160]}")
        past = [f"- {x.what}: {'kept' if x.kept else 'undone, ' + x.note}" for x in w.steps if x.source == "model"]
        user = (f"Board {w.width:g} x {w.height:g} mm. Errors {s['errors']}, warnings {s['warnings']}, cost {s['cost']:g}.\n\nWarnings:\n"
                + ("\n".join(f"- {f.rule} {f.message}" for f in w.state.findings) or "none")
                + "\n\nNets, worst first (length, shortest possible, signal vias, mm without ground):\n"
                + "\n".join(f"{r['net']}: {r['length']} / {r['shortest']} mm, {r['vias']} vias, {r['no_ground']} mm{' (locked)' if r['locked'] else ''}" for r in net_table(w)[:16])
                + ("\n\nThe user wants these parts on these sides, keep them there: " + ", ".join(f"{r} {s}" for r, s in w.b.sides.items()) if w.b.sides else "")
                + "\n\nParts:\n" + "\n".join(parts) + "\n\nTried so far:\n" + ("\n".join(past) or "nothing"))
        pics = [picture.draw(d, w.width, w.height, l) for l in LAYERS]
        try:
            c = client.ask("tune", "main", SYSTEM, user, Change, images=pics, think=4000)  # without a limit one step once took six minutes
        except LLMError as e:
            return f"stopped: {e}"
        if c.action == "stop":
            return f"the model sees nothing more worth changing: {c.problem}"
        ok = _apply(w, c)
        fails = 0 if ok else fails + 1
        if fails >= patience:
            return f"{patience} changes in a row did not help"
    return "round limit reached"


def _apply(w: Workbench, c: Change) -> bool:
    if c.action == "reroute":
        what = f"re-route {c.net} through {[(p.x, p.y) for p in c.through]} side {c.side} ({c.problem[:120]})"
        if c.net not in w.b.nets or c.net == GND:
            return w.attempt("model", what, None, f"there is no signal net {c.net}")
        points = [(p.x, p.y) for p in c.through[:4]]
        avoid = [(min(a.x0, a.x1), min(a.y0, a.y1), max(a.x0, a.x1), max(a.y0, a.y1)) for a in c.avoid[:6]]
        back = {"front": 3.0, "back": 0.5, "any": 1.0}[c.side]
        return w.twice(lambda guard: w.attempt("model", what, w.reroute(w.state.dump, c.net, points, avoid, back_cost=back, guard=guard)))
    what = f"move {c.ref} to ({c.x}, {c.y}) rotation {c.rot} ({c.problem[:120]})"
    if None in (c.ref, c.x, c.y, c.rot):
        return w.attempt("model", what, None, "a move needs ref, x, y and rot")
    if c.ref not in {q.ref for q in w.b.circuit.components}:
        return w.attempt("model", what, None, f"there is no part {c.ref}")
    return w.shift("model", what, c.ref, round(c.x, 1), round(c.y, 1), c.rot)


def open_bench(b: Board, folder: Path, name: str, width: float, height: float) -> Workbench:
    """A routed candidate folder as a workbench."""
    run = Run(b.circuit, BoardSpec(width=width, height=height, places={}), folder, priced=True)
    run.built = json.loads((folder / "work" / "build.result.json").read_text(encoding="utf-8"))
    import hashlib
    run.rules_hash = hashlib.sha256(run.pro.read_bytes()).hexdigest()
    return Workbench(b, run, width, height)
