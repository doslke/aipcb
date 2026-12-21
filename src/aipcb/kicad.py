"""Thin wrappers around kicad-cli and the KiCad Python worker."""
from __future__ import annotations

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from . import config

WORKER = Path(__file__).resolve().parent.parent / "kicad_worker" / "board.py"


class ToolError(RuntimeError):
    pass


def run(cmd: list, timeout: int = 120, cwd: Path | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONUTF8"] = "1"
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, timeout=timeout, cwd=cwd, env=env,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ToolError(f"{Path(str(cmd[0])).name} did not finish within {timeout} s") from None
    out = (p.stdout + b"\n" + p.stderr).decode("utf-8", "replace").strip()
    if p.returncode:
        raise ToolError(f"{Path(str(cmd[0])).name} exited {p.returncode}: {out[-2000:]}")
    return out


def erc(sch: Path, report: Path) -> dict:
    report.unlink(missing_ok=True)
    run([config.kicad_cli(), "sch", "erc", "--severity-all", "--format", "json", "-o", report, sch])
    return json.loads(report.read_text(encoding="utf-8"))


def drc(pcb: Path, report: Path) -> dict:
    report.unlink(missing_ok=True)
    run([config.kicad_cli(), "pcb", "drc", "--severity-all", "--all-track-errors", "--schematic-parity",
         "--format", "json", "-o", report, pcb])
    return json.loads(report.read_text(encoding="utf-8"))


def netlist(sch: Path, out: Path) -> dict[str, frozenset[tuple[str, str]]]:
    out.unlink(missing_ok=True)
    run([config.kicad_cli(), "sch", "export", "netlist", "--format", "kicadxml", "-o", out, sch])
    return {n.get("name"): frozenset((x.get("ref"), x.get("pin")) for x in n.findall("node"))
            for n in ET.parse(out).getroot().find("nets")}


def worker(action: str, job: dict, folder: Path) -> dict:
    """Run one step inside KiCad's own Python; results come back as JSON."""
    job_file, res_file = folder / f"{action}.job.json", folder / f"{action}.result.json"
    job_file.write_text(json.dumps(job, indent=1), encoding="utf-8")
    res_file.unlink(missing_ok=True)
    log = run([config.kicad_python(), WORKER, action, job_file, res_file], timeout=180)
    if not res_file.exists():
        raise ToolError(f"worker {action} produced no result: {log[-2000:]}")
    return json.loads(res_file.read_text(encoding="utf-8"))


def route(dsn: Path, ses: Path, passes: int = 30, timeout: int = 90, threads: int = 2) -> str:
    ses.unlink(missing_ok=True)
    # Bare file names: Freerouting cannot open paths with non-ASCII characters.
    if ses.parent != dsn.parent:
        raise ValueError("DSN and SES must share a folder")
    log = run([config.freerouting(), "-de", dsn.name, "-do", ses.name, "-l", "en", f"--router.autorouter.max_passes={passes}",
               f"--router.max_threads={threads}", "--router.automatic_neckdown=false"],
              timeout=timeout, cwd=dsn.parent)
    if not ses.exists():
        raise ToolError(f"Freerouting wrote no session file: {log[-2000:]}")
    return log
