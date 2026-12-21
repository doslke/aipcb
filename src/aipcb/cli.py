from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from .circuit import CircuitError
from .pipeline import Run

PARTS_URL = "https://cdfer.github.io/jlcpcb-parts-database/jlcpcb-components.sqlite3"


def load_design(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.circuit, mod.board


def fetch_parts() -> int:
    import sqlite3
    import urllib.request

    from .select import catalog
    catalog.DATA.mkdir(exist_ok=True)
    part = catalog.RAW.with_suffix(".part")
    print(f"downloading {PARTS_URL}")
    urllib.request.urlretrieve(PARTS_URL, part)
    db = sqlite3.connect(part)
    n = db.execute("select count(*) from jlc_components").fetchone()[0]
    db.close()
    if n < 100_000:
        raise SystemExit(f"downloaded database has only {n} parts; keeping the old one")
    part.replace(catalog.RAW)
    for name, (rows, usable) in catalog.build().items():
        print(f"{name:12} {usable:6} of {rows:6} usable")
    return 0


def choose(path: Path, out: Path):
    from .select import engine, report
    req = engine.Request.model_validate_json(path.read_text(encoding="utf-8"))
    res = engine.select(req)
    report.write(req, res, out)
    for l in res.lines:
        print(f"{','.join(l.refs):8} {l.part.code:10} {l.part.mpn:24} {l.part.lib:9} ¥{l.unit_cny:.4f} x{l.billed}"
              + (f"  fee ¥{l.fee_cny:.2f}" if l.fee_cny else "") + (f"  ({'; '.join(l.notes)})" if l.notes else ""))
    for r in res.reasons:
        print(f"  ! {r}")
    print(f"{'PASS' if res.ok else 'FAIL'}  parts ¥{res.per_board:.2f} per board" if res.lines else "FAIL  no valid selection")
    return req, res


def run_design(path: Path, out: Path | None, board: bool = False) -> int:
    from .design.compose import DesignSpec
    from .design.run import design
    spec = DesignSpec.model_validate_json(path.read_text(encoding="utf-8"))
    folder = out or Path("runs") / spec.name
    res = design(spec, folder)
    for at in sorted(res.attempts, key=lambda x: (not x.ok, x.cost or 1e9)):
        cost = "      -" if at.cost is None else f"¥{at.cost:6.2f}"
        print(f"{'pass' if at.ok else 'FAIL'}  {cost}  {', '.join(at.choice.values()) or 'only combination'}")
        for t in [at.problem] if at.problem else [f"{f.rule} {f.message}" for f in at.errors]:
            print(f"        {t}")
    for f in res.best.findings if res.best else []:
        print(f"warn  {f.rule} {f.message}")
    if res.gate_error:
        print(f"FAIL  {res.gate_error}")
    if board and res.ok:
        from .layout.run import finish, improve, layout, report
        made = layout(res.best, folder, log=print)
        for c in sorted(made.candidates, key=lambda c: c.rank()):
            s = c.score
            print(f"{'pass' if c.ok else 'FAIL'}  seed {c.seed:3}  {c.seconds:5.1f}s  "
                  + (f"errors {s['errors']} warnings {s['warnings']} cost {s['cost']} vias {s['vias']}" if s else c.problem[:160]))
        steps, why = improve(res.best, made)
        if steps:
            print(f"tuning: cost {made.best.score['cost_before_tuning']} -> {made.best.score['cost']}, {sum(s.kept for s in steps)} of {len(steps)} changes kept")
        run = finish(res.best, made, folder)
        report(res.best, made, run, folder, steps, why)
        for f in made.best.findings if made.best else []:
            print(f"warn  {f.rule} {f.message}")
        if made.gate_error:
            print(f"FAIL  {made.gate_error}")
        print(f"{'PASS' if made.ok else 'FAIL'}  {folder.resolve()}")
        return 0 if made.ok else 1
    print(f"{'PASS' if res.ok else 'FAIL'}  {folder.resolve()}")
    return 0 if res.ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aipcb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build and check a hand-written design")
    b.add_argument("design", type=Path)
    b.add_argument("-p", "--parts", type=Path, help="parts request; fills in the circuit before building")
    b.add_argument("-o", "--out", type=Path)
    d = sub.add_parser("design", help="blocks -> cheapest circuit that passes every rule, as a schematic")
    d.add_argument("spec", type=Path)
    d.add_argument("-o", "--out", type=Path)
    m = sub.add_parser("make", help="design, then place and route: everything up to production files")
    m.add_argument("spec", type=Path)
    m.add_argument("-o", "--out", type=Path)
    q = sub.add_parser("ask", help="plain-language request -> board, with a language model")
    q.add_argument("request", help="the request itself, or @file.txt")
    q.add_argument("-o", "--out", type=Path)
    q.add_argument("--limit", type=float, default=5.0, help="most to spend on model calls, CNY (default 5)")
    q.add_argument("--usd-cny", type=float, default=6.7)
    q.add_argument("--stop-after", choices=["plan", "schematic", "board"], default="board")
    q.add_argument("--no-review", action="store_true")
    q.add_argument("--no-model-tuning", action="store_true")
    q.add_argument("--accept-review", action="store_true", help="export even though the review confirmed a serious fault; recorded in the report")
    q.add_argument("--main", default="qwen4-max")
    q.add_argument("--review-model", default="deepseek-v4-pro")
    q.add_argument("--mode", choices=["auto", "live", "replay"], default="auto")
    s = sub.add_parser("select", help="choose parts within price limits")
    s.add_argument("request", type=Path)
    s.add_argument("-o", "--out", type=Path)
    sub.add_parser("fetch-parts", help="download the parts snapshot (about 520 MB) into data/")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.cmd == "fetch-parts":
        return fetch_parts()
    try:
        if a.cmd in ("design", "make"):
            return run_design(a.spec, a.out, board=a.cmd == "make")
        if a.cmd == "ask":
            from .ask import run_ask
            return run_ask(a)
        if a.cmd == "select":
            return 0 if choose(a.request, a.out or Path("runs") / a.request.name.split(".")[0])[1].ok else 1
        circuit, board = load_design(a.design)
        out = a.out or Path("runs") / circuit.name
        if a.parts:
            from .select import report
            req, res = choose(a.parts, out)
            if not res.ok:
                return 1
            circuit = report.apply(circuit, req, res)
    except (ValueError, CircuitError, FileNotFoundError) as e:
        print(f"FAIL  {e}")
        return 1
    run = Run(circuit, board, out, priced=bool(a.parts))
    ok = run.execute()
    for g in run.gates:
        print(f"{'pass' if g.ok else 'FAIL'}  {g.id:9} {g.title}")
        for d in g.detail:
            print(f"        {d}")
    print(f"{'PASS' if ok else 'FAIL'}  {run.dir}  {sum(run.timing.values()):.1f}s")
    if not ok:
        print((run.dir / "report.md").read_text(encoding="utf-8").splitlines()[2])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
