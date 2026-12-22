"""Place and route many candidates, keep the best one that passes everything."""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from shapely.geometry import Polygon

from .. import kicad
from ..board import BoardSpec, Place
from ..design.compose import GND
from ..design.rules import Board, Finding
from ..design.run import Attempt
from ..pipeline import GateFailed, Run
from . import intent, rules
from .place import Placement, Problem, board_size, place
from .router import Router, stitching

SEEDS, ROUTED, ROUNDS = 24, 6, 3


@dataclass
class Candidate:
    seed: int
    size: tuple[float, float]
    place_cost: float
    problem: str = ""
    findings: list[Finding] = field(default_factory=list)
    score: dict = field(default_factory=dict)
    hidden: list[str] = field(default_factory=list)
    seconds: float = 0.0
    folder: str = ""

    @property
    def ok(self) -> bool:
        return not self.problem and self.score.get("errors") == 0

    def rank(self):
        return (not self.ok, self.score.get("errors", 99), self.score.get("warnings", 99), self.score.get("cost", 1e9) + 2 * len(self.hidden), self.seed)


def electrical(at: Attempt) -> Board:
    return Board.of(at.assembly, at.circuit, {r: l.part for l in at.result.lines for r in l.refs})


def classes(b: Board) -> None:
    """Net classes from the current each rail carries."""
    for n in b.circuit.nets:
        n.cls = "Default"
        if n.name in b.volts and n.name != GND:
            n.cls = "Power" if b.draw(n.name) > 0.8 else "Rail"


def critical(b: Board, dump: dict, w: float, h: float) -> list[dict]:
    """Switch nodes and bootstrap connections, laid first on the front and locked."""
    r = Router(dump, w, h)
    ops = []
    pads = lambda net, ref: [p for p in dump["pads"] if p["net"] == net and p["ref"] == ref and "F.Cu" in p["layers"]]
    for ref, c in b.of_kind("buck"):
        sw, boot = b.net(ref, c.sw), b.net(ref, c.boot)
        jobs = [(sw, ref, l, 0.5) for l in b.on(sw, "inductor")] + [(boot, ref, q, 0.25) for q in b.on(boot, "mlcc")]
        for net, a, z, width in jobs:
            got = r.route(net, pads(net, a), pads(net, z), width, via_cost=1e6)
            if got and not got.vias:
                r.commit(got)
                ops += got.ops(locked=True)
    return ops + escapes(dump)


def mend_spokes(run: Run, geo: dict) -> None:
    """Pads whose thermal spokes are blocked get them turned by 45 degrees, or back."""
    rep = kicad.drc(run.pcb, run.work / "drc.json")
    ops = []
    dump = None
    for v in rep["violations"]:
        if v["type"] != "starved_thermal":
            continue
        dump = dump or kicad.worker("dump", geo, run.work)
        for i in v["items"]:
            x, y = i["pos"]["x"] - 50, i["pos"]["y"] - 50
            ops += [{"op": "spokes", "ref": p["ref"], "num": p["num"], "angle": 0 if p["spokes"] == 45 else 45} for p in dump["pads"] if math.hypot(p["x"] - x, p["y"] - y) < 0.01 and p["net"] == GND]
    if ops:
        kicad.worker("edit", geo | {"ops": ops}, run.work)


def escapes(dump: dict, reach: float = 0.25) -> list[dict]:
    """Short locked tracks out of pads that touch a no-copper area.

    The autorouter keeps its clearance from such an area and would treat the pad as walled in.
    """
    ops = []
    for k in dump["keepouts"]:
        if "F.Cu" not in k["layers"]:
            continue
        zone = Polygon(k["poly"]).buffer(0)
        cx, cy = zone.centroid.x, zone.centroid.y
        x0, y0, x1, y1 = zone.bounds
        for p in dump["pads"]:
            pad = Polygon(p["poly"])
            if not p["net"] or p["net"].startswith("unconnected-") or zone.distance(pad) > 0.1 or "F.Cu" not in p["layers"]:
                continue
            a, b, c, d = pad.bounds
            if c - a >= d - b:  # leave along the pad's long side, away from the middle
                end = [(x1 + reach + 0.15) if p["x"] > cx else (x0 - reach - 0.15), p["y"]]
            else:
                end = [p["x"], (y1 + reach + 0.15) if p["y"] > cy else (y0 - reach - 0.15)]
            ops.append({"op": "track", "net": p["net"], "layer": "F.Cu", "a": [p["x"], p["y"]], "b": [round(end[0], 3), round(end[1], 3)],
                        "w": round(min(0.2, c - a, d - b), 3), "locked": True})
    return ops


def try_one(at: Attempt, pr: Problem, pl: Placement, folder: Path) -> Candidate:
    """Build, route, pour, stitch and judge one placement."""
    t = time.perf_counter()
    c = Candidate(pl.seed, (pr.width, pr.height), round(pl.cost, 1), folder=str(folder))
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "work").mkdir(parents=True)
    b = electrical(at)
    classes(b)
    spec = BoardSpec(width=pr.width, height=pr.height, places={r: Place(x=s.x, y=s.y, rot=s.rot) for r, s in pl.spots.items()})
    run = Run(b.circuit, spec, folder, priced=True)
    geo = {"pcb": str(run.pcb)}
    try:
        run.schematic()
        run.place()
        c.hidden = run.built["hidden_references"]
        ops = critical(b, kicad.worker("dump", geo, run.work), pr.width, pr.height)
        if ops:
            kicad.worker("edit", geo | {"ops": ops}, run.work)
        run.locked = len(ops)
        run.route()
        vias = stitching(kicad.worker("dump", geo, run.work), pr.width, pr.height)
        kicad.worker("edit", geo | {"ops": vias}, run.work)  # also clears whatever islands are left
        mend_spokes(run, geo)
        run.check_board()
        l = rules.Layout(b, kicad.worker("dump", geo, run.work), pr.width, pr.height)
        c.findings = rules.check(l)
        c.score = rules.score(l, c.findings) | {"stitching": len(vias)}
    except (GateFailed, kicad.ToolError, ValueError) as e:
        c.problem = str(e)[:1500]
    (folder / "work" / "gates.json").write_text(json.dumps([asdict(g) for g in run.gates], ensure_ascii=False), encoding="utf-8")
    c.seconds = round(time.perf_counter() - t, 1)
    return c


@dataclass
class LayoutOutcome:
    candidates: list[Candidate]
    best: Candidate | None
    gate_error: str = ""

    @property
    def ok(self) -> bool:
        return self.best is not None and not self.gate_error


def layout(at: Attempt, folder: Path, log=lambda s: None, seeds: int = SEEDS, routed: int = ROUTED, rounds: int = ROUNDS) -> LayoutOutcome:
    spec = at.assembly.spec
    b = electrical(at)
    it = intent.derive(b)
    fps = {c.ref: c.footprint for c in b.circuit.components}
    nets = {n: sorted(v) for n, v in b.nets.items() if n != GND}
    sides = {r: spec.sides[c.block] for c in b.circuit.components if c.block in spec.sides and (r := c.ref) in it.edge}
    w, h = (spec.board.width, spec.board.height) if spec.board else board_size(fps, it.edge)
    pool = folder / "candidates"
    shutil.rmtree(pool, ignore_errors=True)
    tried: list[Candidate] = []
    cores = max(2, (os.cpu_count() or 4) - 2)
    with ProcessPoolExecutor(min(cores, seeds)) as ex:
        for k in range(rounds):
            pr = Problem(w, h, fps, nets, it, sides)
            pls = list(ex.map(place, [pr] * seeds, range(k * seeds, (k + 1) * seeds)))
            pls = sorted((p for p in pls if p.clear), key=lambda p: (p.cost, p.seed))[:routed]
            log(f"round {k + 1}: {w:g} x {h:g} mm, {len(pls)} placements to route")
            now = list(ex.map(try_one, [at] * len(pls), [pr] * len(pls), pls, [pool / str(p.seed) for p in pls]))
            tried += now
            if any(c.ok for c in now):
                break
            if not spec.board:  # no user limit: give the parts more room
                w, h = float(round(w * 1.08)), float(round(h * 1.08))
    good = sorted((c for c in tried if c.ok), key=Candidate.rank)
    return LayoutOutcome(tried, good[0] if good else None)


def improve(at: Attempt, out: LayoutOutcome, model=None, rounds: int = 12) -> tuple[list, str]:
    """Fine-tune the winner in place: first by program, then with a model when one is given."""
    from . import tune
    if not out.best:
        return [], ""
    b = electrical(at)
    classes(b)
    w = tune.open_bench(b, Path(out.best.folder), at.circuit.name, *out.best.size)
    first = dict(w.state.score)
    tune.plain(w)
    why = tune.with_model(w, model, rounds) if model else ""
    out.best.score = out.best.score | w.state.score | {"cost_before_tuning": first["cost"]}
    out.best.findings = w.state.findings
    if w.hidden is not None:
        out.best.hidden = w.hidden
    return w.steps, why


def finish(at: Attempt, out: LayoutOutcome, folder: Path, approve=None) -> Run | None:
    """Copy the winner next to the schematic, check it again there and export production files.

    approve(run) may return reasons not to export; the board is kept, the production files are not made.
    """
    name = at.circuit.name
    for old in (folder / f"{name}.kicad_pcb", folder / "production"):
        shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
    if not out.best:
        return None
    b = electrical(at)
    classes(b)
    src = Path(out.best.folder)
    run = Run(b.circuit, BoardSpec(width=out.best.size[0], height=out.best.size[1], places={}), folder, priced=True)
    run.work.mkdir(parents=True, exist_ok=True)
    try:
        run.schematic()
        shutil.copy2(src / f"{name}.kicad_pcb", run.pcb)
        run.built = json.loads((src / "work" / "build.result.json").read_text(encoding="utf-8"))
        run.check_board()
        if approve and (stop := approve(run)):
            raise GateFailed("review: " + "; ".join(stop))
        run.export()
    except (GateFailed, kicad.ToolError, ValueError) as e:
        out.gate_error = str(e)
    shutil.rmtree(folder / "candidates", ignore_errors=True)
    return run


def report(at: Attempt, out: LayoutOutcome, run: Run | None, folder: Path, steps=(), why: str = "") -> None:
    data = {"ok": out.ok, "gate_error": out.gate_error, "best": out.best and out.best.seed, "candidates": [asdict(c) | {"ok": c.ok, "folder": ""} for c in out.candidates],
            "gates": [asdict(g) for g in run.gates] if run else [], "waived": run.waived if run else [], "tuning": [asdict(s) for s in steps], "tuning_ended": why}
    (folder / "layout.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# {at.circuit.name}: {'board ready' if out.ok else 'NO VALID BOARD'}", ""]
    if out.best:
        s = out.best
        md += [f"{s.size[0]:g} x {s.size[1]:g} mm, 2 layers. {s.score['vias']} signal vias, {s.score['stitching']} ground stitching vias, "
               f"{s.score['no_ground_mm']:g} of {s.score['signal_mm']:g} mm of signal track without ground opposite.", ""]
    if out.gate_error:
        md += [f"Stopped: {out.gate_error}", ""]
    md += ["## Candidates", "", "| Seed | Size mm | Errors | Warnings | Cost | Vias | Detour mm | Result |", "|---|---|---|---|---|---|---|---|"]
    for c in sorted(out.candidates, key=Candidate.rank):
        s = c.score
        why = c.problem.replace("|", "/")[:200] or "; ".join(f"{f.rule} {f.message}" for f in c.findings if f.severity == "error") or ("chosen" if c is out.best else "valid")
        md.append(f"| {c.seed} | {c.size[0]:g} x {c.size[1]:g} | {s.get('errors', '-')} | {s.get('warnings', '-')} | {s.get('cost', '-')} | {s.get('vias', '-')} | {s.get('detour_mm', '-')} | {why} |")
    if out.best:
        if steps:
            kept = [s for s in steps if s.kept]
            md += ["", "## Fine tuning", "", f"Cost {out.best.score.get('cost_before_tuning')} -> {out.best.score['cost']}. "
                   + ", ".join(f"{src}: {sum(s.kept for s in steps if s.source == src)} of {sum(s.source == src for s in steps)} changes kept" for src in dict.fromkeys(s.source for s in steps)) + (f". {why}" if why else ""), ""]
            md += [f"- {s.what}: {s.before:g} -> {s.after:g}" for s in kept]
        warn = [f for f in out.best.findings if f.severity == "warn"]
        md += ["", "## Warnings on the chosen board", ""] + ([f"- {f.rule} {f.message}. {f.fix}" for f in warn] or ["None."])
        if out.best.hidden:
            md += ["", f"No clear silkscreen space for: {', '.join(out.best.hidden)}. These references are on the assembly drawing (F.Fab) only."]
    if run:
        md += ["", "## Gates", "", "| Gate | Check | Result |", "|---|---|---|"] + [f"| {g.id} | {g.title} | {'pass' if g.ok else 'FAIL'} |" for g in run.gates]
        if run.waived:
            md += ["", "Waived, with reason:", ""] + [f"- {x}" for x in run.waived]
    md += ["", "Layout rules applied:", ""] + [f"- {k}: {t}" for k, t in rules.LAYOUT_RULES.items()]
    md += ["", "Rotation in the position file follows KiCad. The assembly house may define zero degrees differently: check every part in its preview.",
           "Have the board reviewed before ordering, and bench-test the first one.", ""]
    (folder / "layout.md").write_text("\n".join(md), encoding="utf-8")
