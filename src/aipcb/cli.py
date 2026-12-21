from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from .pipeline import Run


def load_design(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.circuit, mod.board


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aipcb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build and check a hand-written design")
    b.add_argument("design", type=Path)
    b.add_argument("-o", "--out", type=Path)
    a = ap.parse_args(argv)
    circuit, board = load_design(a.design)
    run = Run(circuit, board, a.out or Path("runs") / circuit.name)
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
