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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aipcb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build and check a hand-written design")
    b.add_argument("design", type=Path)
    b.add_argument("-p", "--parts", type=Path, help="parts request; fills in the circuit before building")
    b.add_argument("-o", "--out", type=Path)
    s = sub.add_parser("select", help="choose parts within price limits")
    s.add_argument("request", type=Path)
    s.add_argument("-o", "--out", type=Path)
    sub.add_parser("fetch-parts", help="download the parts snapshot (about 520 MB) into data/")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.cmd == "fetch-parts":
        return fetch_parts()
    try:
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
