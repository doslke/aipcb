"""Selection results as files, and as values written into a circuit."""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..circuit import Circuit
from .engine import Request, Result
from .units import fmt


def value_text(p) -> str:
    v = p.params
    if p.category == "resistor":
        return fmt(v["resistance"], "Ω").replace("Ω", "") if v["resistance"] >= 1000 else fmt(v["resistance"], "Ω")
    if p.category in ("mlcc", "tantalum"):
        return f"{fmt(v['capacitance'], 'F')} {fmt(v['voltage'], 'V')}"
    if p.category == "inductor":
        return fmt(v["inductance"], "H")
    if p.category == "led":
        return v["color"]
    return p.mpn


def apply(circuit: Circuit, req: Request, res: Result) -> Circuit:
    """Copy of the circuit with the chosen parts filled in."""
    if not res.ok:
        raise ValueError("cannot apply a failed selection")
    want, have = {c.ref for c in circuit.components}, {r for s in req.slots for r in s.refs}
    if want != have:
        raise ValueError(f"parts request and circuit disagree on {sorted(want ^ have)}")
    out = circuit.model_copy(deep=True)
    for line in res.lines:
        for ref in line.refs:
            c = out.component(ref)
            c.symbol, c.footprint = line.mapped
            c.value = value_text(line.part)
            c.attrs = {**c.attrs, "LCSC": line.part.code, "MPN": line.part.mpn}
    before, after = circuit.netlist(), out.netlist()  # raises if a pin name no longer exists
    for name in before:  # generic symbols may be swapped, but only like for like
        if before[name] != after[name]:
            raise ValueError(f"net {name} changed when parts were filled in")
    return out


def write(req: Request, res: Result, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    day = lambda t: time.strftime("%Y-%m-%d", time.gmtime(t))
    rate = req.costs.usd_cny
    data = {"ok": res.ok, "boards": req.boards, "per_board_cny": round(res.per_board, 4), "usd_cny": rate, "reasons": res.reasons,
            "lines": [{"refs": l.refs, "lcsc": l.part.code, "mpn": l.part.mpn, "maker": l.part.mfr, "package": l.part.package,
                       "library": l.part.lib, "billed": l.billed, "unit_cny": round(l.unit_cny, 5), "parts_cny": round(l.parts_cny, 4),
                       "fee_cny": round(l.fee_cny, 2), "stock": l.part.stock, "price_date": day(l.part.fetched), "symbol": l.mapped.symbol,
                       "footprint": l.mapped.footprint, "params": l.part.params, "datasheet": l.part.datasheet, "notes": l.notes} for l in res.lines],
            "slots": [{"id": s.slot.id, "funnel": s.funnel, "blockers": s.blockers} for s in res.slots]}
    (folder / "selection.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# Parts for {req.name}: {'OK' if res.ok else 'NO VALID SELECTION'}", ""]
    md += [f"- {r}" for r in res.reasons] + ([""] if res.reasons else [])
    if res.lines:
        md += [f"{'Cost' if res.ok else 'Cheapest valid choice, over budget'}: **¥{res.per_board:.2f} per board** for {req.boards} boards"
               + (f" (limit ¥{req.price.bom_max:g})" if req.price.bom_max else "")
               + (", feeder fees included." if req.price.include_feeder_fee else ", feeder fees not included."), "",
               "| Refs | Part | Package | Library | Pieces billed | Unit ¥ | Parts ¥ | Fee ¥ | Stock | Price from | Notes |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {', '.join(l.refs)} | {l.part.code} {l.part.mpn} | {l.part.package} | {l.part.lib} | {l.billed} | {l.unit_cny:.4f} | {l.parts_cny:.2f} "
               f"| {l.fee_cny:.2f} | {l.part.stock} | {day(l.part.fetched)} | {'; '.join(l.notes)} |" for l in res.lines]
    md += ["", "How each slot was narrowed down:", ""]
    md += [f"- **{s.slot.id}**: " + " -> ".join(f"{n} ({k})" for k, n in s.funnel) for s in res.slots]
    md += ["", f"Prices are a snapshot of JLCPCB's US-dollar list, converted at {rate} CNY/USD. They exclude PCB, assembly set-up, "
           f"solder joints, tax and shipping. The feeder fee is assumed to be ${req.costs.feeder_fee_usd:g} per extended part. "
           "Check price and stock again before ordering.", ""]
    (folder / "selection.md").write_text("\n".join(md), encoding="utf-8")
