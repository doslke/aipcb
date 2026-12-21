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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import Point as ShapelyPoint, Polygon

from .. import kicad
from ..board import BoardSpec
from ..design.compose import GND
from ..design.rules import Board, Finding
from ..llm.client import Client, LLMError
from ..pipeline import GateFailed, Run
from ..project import CLASSES
from . import geometry, picture, rules
from .router import LAYERS, Route, Router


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
        if not ops:
            self.steps.append(Step(source, what, False, reason or "no legal route found", before))
            return False
        try:
            kicad.worker("edit", self.geo | {"ops": ops}, self.run.work)
            new = self.measure()
        except (GateFailed, kicad.ToolError) as e:
            self._undo()
            self.steps.append(Step(source, what, False, f"broke a rule: {str(e)[:300]}", before))
            return False
        if new.rank < self.state.rank:
            self.state = new
            shutil.copy2(self.run.pcb, self.saved)
            self.steps.append(Step(source, what, True, "better", before, new.score["cost"]))
            return True
        self._undo()
        self.steps.append(Step(source, what, False, f"not better: errors {new.score['errors']}, warnings {new.score['warnings']}, cost {new.score['cost']:g}", before, new.score["cost"]))
        return False

    def _undo(self) -> None:
        shutil.copy2(self.saved, self.run.pcb)

    # -- changes ----------------------------------------------------------------------
    def width_of(self, net: str) -> float:
        return CLASSES[next(n.cls for n in self.b.circuit.nets if n.name == net)]["track_width"]

    def reroute(self, dump: dict, net: str, points=(), avoid=(), back_cost: float = 1.0, via_cost: float = 4.0) -> list[dict] | None:
        """Take a net's tracks out and lay it again through the given points."""
        base = dict(dump, tracks=[t for t in dump["tracks"] if t["net"] != net or t["locked"]], vias=[v for v in dump["vias"] if v["net"] != net or v.get("locked")])
        r = Router(base, self.width, self.height)
        got = connect(r, net, self.width_of(net), points, avoid, back_cost, via_cost)
        return None if got is None else [{"op": "clear_net", "net": net}] + got.ops()

    def relocate(self, ref: str, x: float, y: float, rot: int) -> tuple[list[dict] | None, str]:
        """Move a part and lay every net it touches again."""
        part = next((c for c in self.b.circuit.components if c.ref == ref), None)
        if part is None:
            return None, f"there is no part {ref}"
        fp = geometry.load(part.footprint)
        pads = [p for p in self.state.dump["pads"] if p["ref"] == ref]
        for q in fp.body:
            a, c, e, f = geometry.turn_rect(q, rot)
            if x + a < 0.3 or y + c < 0.3 or x + e > self.width - 0.3 or y + f > self.height - 0.3:
                return None, "the part would hang over the edge"
        d = json.loads(json.dumps(self.state.dump))
        nets = sorted({p["net"] for p in pads if p["net"] and p["net"] != GND and not p["net"].startswith("unconnected-")})
        if any(t["locked"] for t in d["tracks"] if t["net"] in nets):
            return None, f"{ref} is held by a locked critical track"
        # Ground stubs that end on the part go with it; the pour picks the pads up again.
        shapes = [Polygon(p["poly"]).buffer(0.2) for p in pads]
        stubs = [t for t in d["tracks"] if t["net"] == GND and not t["locked"] and any(s.contains(ShapelyPoint(e)) for s in shapes for e in (t["a"], t["b"]))]
        d["tracks"] = [t for t in d["tracks"] if t not in stubs]
        place = {}
        for p in fp.pads:
            px, py = geometry.turn(p.x, p.y, rot)
            x0, y0, x1, y1 = geometry.turn_rect((p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2), rot)
            place.setdefault(p.num, []).append((x + px, y + py, [[x + x0, y + y0], [x + x1, y + y0], [x + x1, y + y1], [x + x0, y + y1]]))
        for p in d["pads"]:
            if p["ref"] == ref:
                p["x"], p["y"], p["poly"] = place[p["num"]].pop(0)
        d["tracks"] = [t for t in d["tracks"] if t["net"] not in nets]
        d["vias"] = [v for v in d["vias"] if v["net"] not in nets]
        ops = [{"op": "clear_net", "net": n} for n in nets] + [{"op": "move", "ref": ref, "x": x, "y": y, "rot": rot}]
        ops += [{"op": "delete_track", "net": GND, "a": t["a"], "b": t["b"]} for t in stubs]
        r = Router(d, self.width, self.height)
        for n in sorted(nets, key=lambda n: sum(p["net"] == n for p in d["pads"])):
            got = connect(r, n, self.width_of(n))
            if got is None:
                return None, f"{n} could not be laid again with {ref} there"
            ops += got.ops()
        return ops, ""


def connect(r: Router, net: str, width: float, points=(), avoid=(), back_cost: float = 1.0, via_cost: float = 4.0) -> Route | None:
    """Join all pads of a net into one tree, nearest first, passing through any given points."""
    todo = [p for p in r.d["pads"] if p["net"] == net]
    have = [t for t in r.d["tracks"] if t["net"] == net]
    if len(todo) < 2:
        return Route()
    marks = [{"x": min(max(x, 0.6), r.w - 0.6), "y": min(max(y, 0.6), r.h - 0.6), "layers": list(LAYERS)} for x, y in points]
    out = Route()
    tree = [todo.pop(0)]
    queue = marks

    def along(tracks):
        pts = []
        for t in tracks:
            n = max(1, int(math.dist(t["a"], t["b"]) / r.step))
            pts += [{"x": t["a"][0] + (t["b"][0] - t["a"][0]) * k / n, "y": t["a"][1] + (t["b"][1] - t["a"][1]) * k / n, "layers": [t["layer"]]} for k in range(n + 1)]
        return pts

    def absorb():  # pads already joined through kept tracks
        moved = True
        while moved:
            moved = False
            for t in list(have):
                if any(math.dist((q["x"], q["y"]), e) < 0.2 and t["layer"] in q["layers"] for q in tree for e in (t["a"], t["b"])):
                    have.remove(t)
                    tree.extend(along([t]))
                    moved = True
            for p in list(todo):
                if any(math.dist((q["x"], q["y"]), (p["x"], p["y"])) < 0.2 and set(q["layers"]) & set(p["layers"]) for q in tree):
                    todo.remove(p)
                    tree.append(p)
                    moved = True
    absorb()
    while queue or todo:
        if queue:
            goal = queue.pop(0)
        else:
            goal = min(todo, key=lambda p: min(math.dist((p["x"], p["y"]), (q["x"], q["y"])) for q in tree))
            todo.remove(goal)
        got = r.route(net, tree, [goal], width, avoid=avoid, back_cost=back_cost, via_cost=via_cost)
        if got is None:
            return None
        r.d["tracks"] = r.d["tracks"] + [dict(t, locked=False) for t in got.tracks]
        r.d["vias"] = r.d["vias"] + got.vias
        out.tracks += got.tracks
        out.vias += got.vias
        out.length += got.length
        tree += along(got.tracks) + [goal] + [{"x": v["x"], "y": v["y"], "layers": list(LAYERS)} for v in got.vias]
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


def plain(w: Workbench, nets: int = 10, seconds: float = 90) -> None:
    """Without a model: lay each of the worst nets again, a few ways, and keep what helps."""
    end = time.perf_counter() + seconds
    done: set[str] = set()
    while time.perf_counter() < end and len(done) < nets:
        row = next((r for r in net_table(w) if r["net"] not in done and r["cost"] > 2 and not r["locked"]), None)
        if row is None:
            return
        done.add(row["net"])
        for back, via in ((1.6, 4.0), (1.0, 2.5)):
            if w.attempt("plain", f"re-route {row['net']}", w.reroute(w.state.dump, row["net"], back_cost=back, via_cost=via)):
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

Look for what a plain re-route cannot see: a part in the way of several nets, a part turned so that its connections cross, tracks that cut the ground plane in two, noisy tracks beside sensitive ones, a detour that one better corridor would remove. Prefer the change with the largest likely gain. Move small parts, not connectors or large chips. Keep capacitors within 3 mm of the pin they serve.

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
            parts.append(f"{c.ref} {c.value} at ({sum(p['x'] for p in ps) / len(ps):.1f}, {sum(p['y'] for p in ps) / len(ps):.1f}): {', '.join(nets)[:160]}")
        past = [f"- {x.what}: {'kept' if x.kept else 'undone, ' + x.note}" for x in w.steps if x.source == "model"]
        user = (f"Board {w.width:g} x {w.height:g} mm. Errors {s['errors']}, warnings {s['warnings']}, cost {s['cost']:g}.\n\nWarnings:\n"
                + ("\n".join(f"- {f.rule} {f.message}" for f in w.state.findings) or "none")
                + "\n\nNets, worst first (length, shortest possible, signal vias, mm without ground):\n"
                + "\n".join(f"{r['net']}: {r['length']} / {r['shortest']} mm, {r['vias']} vias, {r['no_ground']} mm{' (locked)' if r['locked'] else ''}" for r in net_table(w)[:16])
                + "\n\nParts:\n" + "\n".join(parts) + "\n\nTried so far:\n" + ("\n".join(past) or "nothing"))
        pics = [picture.draw(d, w.width, w.height, l) for l in LAYERS]
        try:
            c = client.ask("tune", "main", SYSTEM, user, Change, images=pics)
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
        ops = w.reroute(w.state.dump, c.net, [(p.x, p.y) for p in c.through[:4]], [(min(a.x0, a.x1), min(a.y0, a.y1), max(a.x0, a.x1), max(a.y0, a.y1)) for a in c.avoid[:6]],
                        back_cost={"front": 3.0, "back": 0.5, "any": 1.0}[c.side])
        return w.attempt("model", what, ops)
    what = f"move {c.ref} to ({c.x}, {c.y}) rotation {c.rot} ({c.problem[:120]})"
    if None in (c.ref, c.x, c.y, c.rot):
        return w.attempt("model", what, None, "a move needs ref, x, y and rot")
    ops, why = w.relocate(c.ref, round(c.x, 1), round(c.y, 1), c.rot)
    return w.attempt("model", what, ops, why)


def open_bench(b: Board, folder: Path, name: str, width: float, height: float) -> Workbench:
    """A routed candidate folder as a workbench."""
    run = Run(b.circuit, BoardSpec(width=width, height=height, places={}), folder, priced=True)
    run.built = json.loads((folder / "work" / "build.result.json").read_text(encoding="utf-8"))
    import hashlib
    run.rules_hash = hashlib.sha256(run.pro.read_bytes()).hexdigest()
    return Workbench(b, run, width, height)
