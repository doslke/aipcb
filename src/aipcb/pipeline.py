"""Circuit + board description -> checked KiCad project and production files.

Every gate must pass before the next stage runs. Production files are written
only when all gates have passed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config, kicad, project, schematic, symbols
from .board import BoardSpec
from .circuit import Circuit

# The only checks allowed to be off, with the reason.
ALLOWED_IGNORED = {
    "four_way_junction": "drawing style, no electrical effect",
    "simulation_model_issue": "no SPICE simulation in this flow",
    "tuning_profile_track_geometries": "no length-tuning profiles defined",
}
COPPER = ["F.Cu", "B.Cu"]
LAYERS = COPPER + ["F.Mask", "B.Mask", "F.Paste", "B.Paste", "F.SilkS", "B.SilkS", "Edge.Cuts"]


def _prepare_dsn(dsn: Path, mm: float) -> None:
    """Shrink the outline the router sees: it applies track clearance there, we ask for more at the edge."""
    text = dsn.read_text(encoding="utf-8")
    m = re.search(r"\(boundary\s*\(path pcb 0([\d\s.\-]+)\)\s*\)", text)
    if not m:
        raise kicad.ToolError("no board outline in the routing file")
    v = [float(x) for x in m[1].split()]
    unit = 1000 * mm
    xs, ys = v[::2], v[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if any(x not in (x0, x1) for x in xs) or any(y not in (y0, y1) for y in ys):
        return  # not a plain rectangle: leave it alone, DRC still checks the edge
    inner = [c for x, y in zip(xs, ys) for c in (x + unit if x == x0 else x - unit, y + unit if y == y0 else y - unit)]
    # Ten microns more clearance than we need: the router rounds, and a hair under the limit still fails.
    text = text[:m.end()] + re.sub(r"\(clearance (\d+(?:\.\d+)?)\)", lambda c: f"(clearance {float(c[1]) + 10:g})", text[m.end():])
    dsn.write_text(text[:m.start(1)] + "  " + "  ".join(f"{c:g}" if abs(c) < 1e5 else f"{c:.1f}" for c in inner) + text[m.end(1):], encoding="utf-8", newline="\n")


class GateFailed(RuntimeError):
    pass


@dataclass
class Gate:
    id: str
    title: str
    ok: bool
    detail: list[str] = field(default_factory=list)


class Run:
    def __init__(self, circuit: Circuit, board: BoardSpec, folder: Path, priced: bool = False):
        self.circuit, self.board = circuit, board
        self.dir = folder.resolve()
        self.work = self.dir / "work"
        self.prod = self.dir / "production"
        self.sch = self.dir / f"{circuit.name}.kicad_sch"
        self.pcb = self.dir / f"{circuit.name}.kicad_pcb"
        self.pro = self.dir / f"{circuit.name}.kicad_pro"
        self.priced = priced  # parts were chosen from the catalogue, so each must carry its order code
        self.gates: list[Gate] = []
        self.timing: dict[str, float] = {}
        self.facts: dict = {}
        self.built: dict = {}
        self.waived: list[str] = []
        self.locked: int | None = None  # critical segments laid before autorouting

    # -- gates ---------------------------------------------------------
    def gate(self, id: str, title: str, problems: list[str]) -> None:
        self.gates.append(Gate(id, title, not problems, problems))
        if problems:
            raise GateFailed(f"{id} {title}: " + "; ".join(problems[:5]))

    @staticmethod
    def _describe(v: dict) -> str:
        return f"[{v['severity']}] {v['type']}: {v['description']} ({' / '.join(i['description'] for i in v['items'])})"

    def _nothing_silenced(self, id: str, report: dict) -> None:
        off = [c["key"] for c in report["ignored_checks"] if c["key"] not in ALLOWED_IGNORED]
        changed = hashlib.sha256(self.pro.read_bytes()).hexdigest() != self.rules_hash
        self.gate(id, "no check switched off, rules file untouched",
                  [f"ignored: {k}" for k in off] + (["project rules changed during the run"] if changed else []))

    # -- stages --------------------------------------------------------
    def schematic(self) -> None:
        self.netlist = self.circuit.netlist()
        schematic.write(self.circuit, self.sch)
        project.write(self.circuit, self.dir)
        self.rules_hash = hashlib.sha256(self.pro.read_bytes()).hexdigest()
        self.check_schematic()

    def check_schematic(self) -> None:
        back = kicad.netlist(self.sch, self.work / "netlist.xml")
        # KiCad gives each open pin a net of its own; those must be exactly the pins meant to be open.
        open_nets = {n.replace("/", "{slash}"): sorted(v) for n, v in back.items() if n.startswith("unconnected-(")}
        loose = {n for name in [k for k in back if k.startswith("unconnected-(")] for n in back.pop(name)}
        meant = {n for p in self.circuit.no_connects for n in self.circuit.resolve(p)}
        diff = [f"{n}: expected {sorted(self.netlist.get(n, []))}, file has {sorted(back.get(n, []))}"
                for n in sorted(self.netlist.keys() | back.keys()) if self.netlist.get(n) != back.get(n)]
        diff += [f"pin {r}.{n} is {'open in the file only' if (r, n) in loose else 'meant to be open but is connected'}" for r, n in sorted(loose ^ meant)]
        self.open_nets = open_nets
        self.gate("PR03", "schematic file reads back as the same netlist", diff)
        rep = kicad.erc(self.sch, self.work / "erc.json")
        self._nothing_silenced("PR01-ERC", rep)
        self.gate("ERC", "electrical rules", [self._describe(v) for s in rep["sheets"] for v in s["violations"]])

    def place(self) -> None:
        refs = {c.ref for c in self.circuit.components}
        self.gate("PLACE", "every component placed exactly once",
                  [f"mismatch: {r}" for r in sorted(refs ^ set(self.board.places))])
        comps = []
        for c in self.circuit.components:
            sym = symbols.load(c.symbol)
            fields = {k: sym.prop(k) for k in ("Datasheet", "Description")} | c.attrs
            comps.append({"ref": c.ref, "value": c.value, "footprint": c.footprint, "fields": fields,
                          "uuid": schematic.uid(self.circuit.name, c.ref), **self.board.places[c.ref].model_dump()})
        self.built = kicad.worker("build", {
            "name": self.circuit.name, "pcb": str(self.pcb), "footprint_dir": str(config.footprint_dir()),
            "components": comps, "nets": {k: sorted(v) for k, v in self.netlist.items()} | self.open_nets,
            "width": self.board.width, "height": self.board.height,
            "locked_tracks": [t.model_dump() for t in self.board.locked_tracks]}, self.work)

    def route(self) -> None:
        dsn, ses = self.work / "board.dsn", self.work / "board.ses"
        kicad.worker("export_dsn", {"pcb": str(self.pcb), "dsn": str(dsn)}, self.work)
        _prepare_dsn(dsn, 0.2)
        (self.work / "freerouting.log").write_text(kicad.route(dsn, ses), encoding="utf-8")
        self.facts = kicad.worker("import_ses", {"pcb": str(self.pcb), "ses": str(ses), "pour_net": self.board.pour_net,
                                                     "width": self.board.width, "height": self.board.height, "keep_islands": self.locked is not None}, self.work)
        want = sum(len(t.points) - 1 for t in self.board.locked_tracks) + (self.locked or 0)
        self.gate("LOCK", "locked critical tracks survived autorouting",
                  [] if self.facts["locked"] == want else [f"expected {want} segments, found {self.facts['locked']}"])

    def check_board(self) -> None:
        rep = kicad.drc(self.pcb, self.work / "drc.json")
        self._nothing_silenced("PR01-DRC", rep)
        # KiCad decides this, not the router: the router can call a fenced-in ground pad connected.
        self.gate("ROUTED", "nothing left unconnected", [self._describe(v) for v in rep["unconnected_items"]])
        self.gate("DRC", "design rules", [self._describe(v) for v in rep["violations"] if not self._waive(v)])
        self.gate("PR02", "board matches schematic", [self._describe(v) for v in rep["schematic_parity"]])

    def _waive(self, v: dict) -> bool:
        """The one accepted finding: we ourselves cut silkscreen lines that hung over the board edge."""
        if v["type"] != "lib_footprint_mismatch":
            return False
        ref = next((r for r in self.built.get("trimmed", []) for i in v["items"] if f" {r}" in f" {i['description']} ".replace("\u00a0", " ")), None)
        if ref is None:
            return False
        self.waived.append(f"{ref} differs from its library footprint: silkscreen lines beyond the board edge were removed")
        return True

    def export(self) -> None:
        cli, tmp, name = config.kicad_cli(), self.work / "production", self.circuit.name
        shutil.rmtree(tmp, ignore_errors=True)
        gerb = tmp / "gerber"
        gerb.mkdir(parents=True)
        kicad.run([cli, "pcb", "export", "gerbers", "--layers", ",".join(LAYERS), "-o", f"{gerb}/", self.pcb])
        kicad.run([cli, "pcb", "export", "drill", "--format", "excellon", "--excellon-units", "mm", "-o", f"{gerb}/", self.pcb])
        kicad.run([cli, "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both",
                   "-o", tmp / f"{name}-pos.csv", self.pcb])
        kicad.run([cli, "sch", "export", "bom", "--fields", "Value,Reference,Footprint,LCSC,MPN,${QUANTITY}",
                   "--labels", "Comment,Designator,Footprint,LCSC Part #,MPN,Qty", "--group-by", "Value,Footprint,LCSC",
                   "--ref-range-delimiter", "", "-o", tmp / f"{name}-bom.csv", self.sch])
        problems = []
        files = {p.name: p for p in gerb.iterdir()}
        for layer in LAYERS:
            hit = [p for n, p in files.items() if f"-{layer.replace('.', '_').replace('SilkS', 'Silkscreen')}." in n]
            if not hit or not hit[0].stat().st_size:
                problems.append(f"no gerber for {layer}")
        if not any(n.endswith(".drl") for n in files):
            problems.append("no drill file")
        want = {c.ref for c in self.circuit.components}
        with open(tmp / f"{name}-bom.csv", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        bom = [r.strip() for row in rows for r in row["Designator"].split(",")]
        if self.priced:
            codes = {r.strip(): row["LCSC Part #"] for row in rows for r in row["Designator"].split(",")}
            problems += [f"{c.ref}: BOM order code {codes.get(c.ref)!r}, chosen part {c.attrs.get('LCSC')!r}"
                         for c in self.circuit.components if not c.attrs.get("LCSC") or codes.get(c.ref) != c.attrs["LCSC"]]
        with open(tmp / f"{name}-pos.csv", encoding="utf-8-sig", newline="") as f:
            pos = [row["Ref"] for row in csv.DictReader(f)]
        for label, got in (("BOM", bom), ("position file", pos)):
            if sorted(got) != sorted(want):
                problems.append(f"{label} lists {sorted(got)}, circuit has {sorted(want)}")
        self.gate("PR04", "production files complete, references agree", problems)
        with zipfile.ZipFile(tmp / f"{name}-gerber.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for n in sorted(files):
                z.write(files[n], n)
        shutil.move(tmp, self.prod)

    # -- driver --------------------------------------------------------
    def execute(self) -> bool:
        self.work.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(self.prod, ignore_errors=True)  # never leave stale output behind a failed run
        error = None
        for stage in (self.schematic, self.place, self.route, self.check_board, self.export):
            t = time.perf_counter()
            try:
                stage()
            except (GateFailed, ValueError, kicad.ToolError) as e:
                error = f"{stage.__name__}: {e}"
            self.timing[stage.__name__] = round(time.perf_counter() - t, 2)
            if error:
                break
        self.report(error)
        return error is None

    def report(self, error: str | None) -> None:
        data = {"name": self.circuit.name, "status": "ok" if error is None else "failed", "error": error,
                "gates": [asdict(g) for g in self.gates], "timing_s": self.timing, "routing": self.facts,
                "checks_off": ALLOWED_IGNORED}
        (self.dir / "report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        lines = [f"# {self.circuit.name}: {'PASS' if error is None else 'FAIL'}", ""]
        if error:
            lines += [f"Stopped at **{error}**", "", "No production files were written.", ""]
        lines += ["| Gate | Check | Result |", "|---|---|---|"]
        lines += [f"| {g.id} | {g.title} | {'pass' if g.ok else 'FAIL: ' + '<br>'.join(g.detail)} |" for g in self.gates]
        lines += ["", "Checks that stay off: " + "; ".join(f"`{k}` ({v})" for k, v in ALLOWED_IGNORED.items()) + ".", "",
                  "Passing these checks does not prove the board works. Have the first board reviewed and bench-tested.", ""]
        (self.dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
