"""What does a model add once the plain tuner has finished? Costs about CNY 1 a board.

    python bench/tuning.py runs/dc_logger runs/usb_meter --limit 3

Each folder must hold a finished board made by "aipcb make", which has had the plain
tuning already. The folder itself is not changed.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aipcb.design.compose import DesignSpec
from aipcb.design.run import evaluate
from aipcb.layout import run as board
from aipcb.layout import tune
from aipcb.llm.client import Client, Config


def bench(folder: Path, limit: float) -> str:
    chosen = json.loads((folder / "design.json").read_text(encoding="utf-8"))["chosen"]
    source = next(p for p in (folder / "design_input.json", Path("examples") / f"{folder.name}.json", Path(folder.as_posix().replace("_noai", "")) / "design_input.json") if p.exists())
    at = evaluate(DesignSpec.model_validate_json(source.read_text(encoding="utf-8")), chosen)
    name = at.circuit.name
    copy = Path("runs/tuning") / folder.name
    shutil.rmtree(copy, ignore_errors=True)
    (copy / "work").mkdir(parents=True)
    for f in (*(f"{name}.{e}" for e in ("kicad_pcb", "kicad_pro", "kicad_sch")), "fp-lib-table", "sym-lib-table"):
        shutil.copy2(folder / f, copy / f)
    waived = json.loads((folder / "layout.json").read_text(encoding="utf-8"))["waived"]
    (copy / "work" / "build.result.json").write_text(json.dumps({"hidden_references": [], "trimmed": [w.split()[0] for w in waived]}), encoding="utf-8")
    b = board.electrical(at)
    board.classes(b)
    size = re.search(r"^([\d.]+) x ([\d.]+) mm", (folder / "layout.md").read_text(encoding="utf-8"), re.M)
    w = tune.open_bench(b, copy, name, float(size[1]), float(size[2]))
    first = w.state.score
    client = Client(Config(limit_cny=limit, log=copy / "model_calls.jsonl"))
    why = tune.with_model(w, client)
    last = w.state.score
    lines = [f"{folder.name}: warnings {first['warnings']} -> {last['warnings']}, cost {first['cost']} -> {last['cost']}; "
             f"{sum(s.kept for s in w.steps)} of {len(w.steps)} steps kept, {sum(s.after is not None for s in w.steps)} legal; {client.summary()}; {why[:160]}"]
    lines += [f"    {'kept ' if s.kept else 'undone'} {s.what[:110]} | {s.note[:150]}" for s in w.steps]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--limit", type=float, default=2.0, help="CNY per board")
    a = ap.parse_args()
    with ThreadPoolExecutor(3) as ex:
        for text in ex.map(lambda f: bench(f, a.limit), a.folders):
            print(text, flush=True)
