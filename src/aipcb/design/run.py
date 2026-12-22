"""Try every verified chip combination and keep the cheapest one that passes every rule."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import kicad, project, schematic
from ..circuit import Circuit
from ..pipeline import GateFailed, Run
from ..select import report as parts_report
from ..select.engine import Result, select
from .compose import Assembly, DesignError, DesignSpec, compose, options, variants
from .rules import RULES, WORTH_AVOIDING, Board, Finding, check

MAX_VARIANTS = 200


@dataclass
class Attempt:
    choice: dict[str, str]
    cost: float | None = None
    problem: str = ""  # could not be composed or bought
    findings: list[Finding] = field(default_factory=list)
    assembly: Assembly | None = None
    result: Result | None = None
    circuit: Circuit | None = None

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.problem and not self.errors

    @property
    def rank(self) -> tuple:
        """Cheapest first, but a design free of the faults worth paying to avoid comes before one that has them."""
        return sum(f.rule in WORTH_AVOIDING for f in self.findings), round(self.cost, 4), len(self.findings), str(self.choice)


def evaluate(spec: DesignSpec, choice: dict[str, str]) -> Attempt:
    at = Attempt(choice)
    try:
        at.assembly = compose(spec, choice)
        at.assembly.circuit.netlist()
    except ValueError as e:
        at.problem = str(e)
        return at
    at.result = select(at.assembly.request)
    if at.result.lines:
        at.cost = at.result.per_board
    if not at.result.ok:
        at.problem = "; ".join(at.result.reasons)
        return at
    at.circuit = parts_report.apply(at.assembly.circuit, at.assembly.request, at.result)
    board = Board.of(at.assembly, at.circuit, {r: l.part for l in at.result.lines for r in l.refs})
    at.findings = check(board)
    # ERC cannot see a supply through a fuse, diode, FET or inductor. The rules have traced these rails.
    direct = {board.reg_out(r) for r, c in board.chips.items() if c.kind == "ldo"}
    for n in at.circuit.nets:
        n.external_power = n.name in board.volts and n.name not in direct
    return at


@dataclass
class Outcome:
    spec: DesignSpec
    attempts: list[Attempt]
    best: Attempt | None
    gate_error: str = ""

    @property
    def ok(self) -> bool:
        return self.best is not None and not self.gate_error

    def remarks(self) -> list[str]:
        """Warnings on the chosen design, and what it would cost to be rid of them."""
        if not self.best or not self.best.findings:
            return []
        out = [f"{f.rule} {f.message}. {f.fix}" for f in self.best.findings]
        better = min((a for a in self.attempts if a.ok and len(a.findings) < len(self.best.findings)), key=lambda a: (len(a.findings), a.cost), default=None)
        if better:
            other = ", ".join(v for k, v in better.choice.items() if v != self.best.choice.get(k))
            out.append(f"With {other} instead there would be {len(better.findings)} warnings, for ¥{better.cost - self.best.cost:.2f} more per board")
        return out


def design(spec: DesignSpec, folder: Path) -> Outcome:
    count = 1
    for v in options(spec).values():
        count *= len(v)
    if count > MAX_VARIANTS:
        raise DesignError(f"{count} chip combinations to try; fix some with a chip parameter (limit {MAX_VARIANTS})")
    attempts = [evaluate(spec, c) for c in variants(spec)]
    good = sorted((a for a in attempts if a.ok), key=lambda a: a.rank)
    out = Outcome(spec, attempts, good[0] if good else None)
    folder.mkdir(parents=True, exist_ok=True)
    for old in (f"{spec.name}.kicad_sch", f"{spec.name}.kicad_pro", f"{spec.name}.kicad_pcb", "selection.md", "selection.json"):
        (folder / old).unlink(missing_ok=True)  # a failed run must not leave an older schematic behind
    shutil.rmtree(folder / "production", ignore_errors=True)
    try:  # the same request can come back under another name; its old board must not lie beside the new one
        before = json.loads((folder / "design.json").read_text(encoding="utf-8"))["name"]
    except (OSError, ValueError, KeyError):
        before = None
    if before and before != spec.name:
        for end in ("sch", "pro", "pcb", "prl"):
            (folder / f"{before}.kicad_{end}").unlink(missing_ok=True)
    gates = []
    if out.best:
        parts_report.write(out.best.assembly.request, out.best.result, folder)
        run = Run(out.best.circuit, None, folder, priced=True)
        run.work.mkdir(exist_ok=True)
        try:
            run.schematic()
        except (GateFailed, ValueError, kicad.ToolError) as e:
            out.gate_error = str(e)
        gates = run.gates
    _write(out, gates, folder)
    return out


def _write(out: Outcome, gates, folder: Path) -> None:
    f_json = lambda f: asdict(f)
    data = {"name": out.spec.name, "ok": out.ok, "chosen": out.best.choice if out.best else None, "gate_error": out.gate_error,
            "attempts": [{"choice": a.choice, "ok": a.ok, "cost_cny": None if a.cost is None else round(a.cost, 3), "problem": a.problem,
                          "findings": [f_json(f) for f in a.findings]} for a in out.attempts],
            "gates": [asdict(g) for g in gates], "rules": {k: t for k, (t, _) in RULES.items()}}
    (folder / "design.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# {out.spec.name}: {'schematic ready' if out.ok else 'NO VALID DESIGN'}", ""]
    if out.best:
        pick = ", ".join(f"{k} = {v}" for k, v in out.best.choice.items()) or "no alternatives to choose from"
        md += [f"Chosen: **{pick}**, parts ¥{out.best.cost:.2f} per board.", ""]
    if out.gate_error:
        md += [f"Stopped: {out.gate_error}", ""]
    md += ["## Combinations tried", "", "| Combination | Parts ¥ | Result |", "|---|---|---|"]
    for a in sorted(out.attempts, key=lambda a: (not a.ok, a.cost or 1e9)):
        why = a.problem or "<br>".join(f"{f.rule} {f.message}" for f in a.errors) or ("chosen" if a is out.best else "valid, but " + "; ".join(f.message for f in a.findings if f.rule in WORTH_AVOIDING) if any(f.rule in WORTH_AVOIDING for f in a.findings) else "valid, costs more")
        md.append(f"| {', '.join(a.choice.values()) or 'only one'} | {'-' if a.cost is None else f'{a.cost:.2f}'} | {why} |")
    if out.best and out.best.findings:
        md += ["", "## Warnings on the chosen design", ""] + [f"- {x}" for x in out.remarks()]
    md += ["", "## Checks applied", "", "KiCad ERC, netlist read-back, and:", ""] + [f"- {k}: {t}" for k, (t, _) in RULES.items()]
    if out.best:
        md += ["", "## Datasheet facts used", ""] + [f"- {r}: {c.source}" for r, c in out.best.assembly.chips.items()]
    md += ["", "These rules cover known mistakes only. Have the schematic reviewed before building it.", ""]
    (folder / "design.md").write_text("\n".join(md), encoding="utf-8")
