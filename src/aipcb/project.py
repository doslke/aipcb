"""Project-level files: design rules, net classes and library tables."""
from __future__ import annotations

import json
from pathlib import Path

from .circuit import Circuit
from .sexpr import S, dumps

# JLCPCB 2-layer, 1 oz limits (jlcpcb.com/capabilities/pcb-capabilities, read 2026-12-21):
# track and gap 0.10, copper to routed edge 0.20, holes from 0.20 mm at no extra cost with a via of
# 0.45 mm or more, silkscreen text at least 1.0 mm high with 0.15 mm lines. We stay above each of them.
RULES = {
    "min_clearance": 0.127, "min_track_width": 0.15, "min_copper_edge_clearance": 0.3,
    "min_through_hole_diameter": 0.2, "min_via_diameter": 0.5, "min_via_annular_width": 0.1,
    "min_hole_clearance": 0.2, "min_hole_to_hole": 0.25, "min_connection": 0.0,
    "min_text_height": 0.8, "min_text_thickness": 0.08, "min_silk_clearance": 0.0,
}
CLASSES = {
    "Default": {"track_width": 0.2, "clearance": 0.15, "via_diameter": 0.6, "via_drill": 0.3},
    "Rail": {"track_width": 0.3, "clearance": 0.15, "via_diameter": 0.6, "via_drill": 0.3},  # fits 0.5 mm pitch pads
    "Power": {"track_width": 0.5, "clearance": 0.2, "via_diameter": 0.8, "via_drill": 0.4},
}
# Checks KiCad ignores by default that we want to hear about. Only ever stricter.
ERC_STRICTER = {"single_global_label": "warning", "footprint_filter": "warning"}
DRC_STRICTER = {k: "warning" for k in ("missing_courtyard", "track_not_centered_on_via",
                                       "footprint_filters_mismatch", "footprint_type_mismatch")}


def _table(kind: str, libs: set[str], base: str, ext: str) -> str:
    rows = [S("lib", S("name", n), S("type", "KiCad"), S("uri", f"${{{base}}}/{n}{ext}"), S("options", ""), S("descr", ""))
            for n in sorted(libs)]
    return dumps(S(kind, S("version", 7), *rows)) + "\n"


def write(circuit: Circuit, folder: Path) -> None:
    unknown = {n.cls for n in circuit.nets} - set(CLASSES)
    if unknown:
        raise ValueError(f"undefined net classes: {unknown}")
    pro = {
        "board": {"design_settings": {"rules": RULES, "rule_severities": DRC_STRICTER}},
        "erc": {"rule_severities": ERC_STRICTER},
        "meta": {"filename": f"{circuit.name}.kicad_pro", "version": 3},
        "net_settings": {
            "classes": [{"name": n, "priority": 2147483647 if n == "Default" else 0,
                         "wire_width": 6, "bus_width": 12, "line_style": 0, **v} for n, v in CLASSES.items()],
            "meta": {"version": 4},
            "netclass_patterns": [{"netclass": n.cls, "pattern": n.name} for n in circuit.nets if n.cls != "Default"],
        },
    }
    (folder / f"{circuit.name}.kicad_pro").write_text(json.dumps(pro, indent=2), encoding="utf-8", newline="\n")
    syms = {c.symbol.split(":")[0] for c in circuit.components} | {"power"}
    fps = {c.footprint.split(":")[0] for c in circuit.components}
    (folder / "sym-lib-table").write_text(
        _table("sym_lib_table", syms, "KICAD10_SYMBOL_DIR", ".kicad_sym"), encoding="utf-8", newline="\n")
    (folder / "fp-lib-table").write_text(
        _table("fp_lib_table", fps, "KICAD10_FOOTPRINT_DIR", ".pretty"), encoding="utf-8", newline="\n")
