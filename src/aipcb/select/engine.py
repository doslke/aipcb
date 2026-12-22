"""Pick one part per slot: hard filters, then an exact cost optimum within budget.

Money is CNY for the user and US dollars in the catalogue; the exchange rate is
an explicit input. When nothing fits, say which limit is in the way and by how much.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal

from ortools.sat.python import cp_model
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import mapping
from .catalog import CATEGORIES, Part, load
from .units import fmt, parse

STALE_DAYS = 120
KEEP = 30  # cheapest candidates kept per slot


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Range(Strict):
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _order(self):
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("price range has min above max")
        return self


class Price(Strict):
    """CNY limits. The narrowest scope wins: slot, then category, then the global range."""
    per_part: Range = Range()
    by_category: dict[str, Range] = {}
    bom_max: float | None = Field(None, gt=0)  # per board, parts plus feeder fees if included
    include_feeder_fee: bool = True


class Costs(Strict):
    usd_cny: float = Field(gt=0)
    feeder_fee_usd: float = Field(3.0, ge=0)  # per extended part type and order; basic/preferred are free


class Constraint(Strict):
    param: str
    op: Literal["=", ">=", "<=", "in", "contains"]
    value: str | float | list[str]

    def __str__(self):
        v = "/".join(self.value) if isinstance(self.value, list) else self.value
        return f"{self.param} {self.op} {v}"


class Slot(Strict):
    id: str
    refs: list[str] = Field(min_length=1)
    category: str
    need: list[Constraint] = []
    packages: list[str] = []
    symbol: str | None = None
    price: Range | None = None
    mpn: str | None = None

    @model_validator(mode="after")
    def _known(self):
        cat = CATEGORIES.get(self.category)
        if not cat:
            raise ValueError(f"slot {self.id}: unknown category {self.category!r}; known: {', '.join(CATEGORIES)}")
        for c in self.need:
            f = cat.fields.get(c.param)
            if not f:
                raise ValueError(f"slot {self.id}: {self.category} has no parameter {c.param!r}; known: {', '.join(cat.fields)}")
            if f.unit is not None:
                if c.op not in ("=", ">=", "<="):
                    raise ValueError(f"slot {self.id}: {c.param} is a number, {c.op!r} does not apply")
                _number(c.value, f.unit, f"slot {self.id}: {c.param}")
            elif c.op in (">=", "<="):
                raise ValueError(f"slot {self.id}: {c.param} is text, {c.op!r} does not apply")
        return self


class Request(Strict):
    name: str
    boards: int = Field(gt=0, le=100000)
    costs: Costs
    price: Price = Price()
    slots: list[Slot] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self):
        for what, items in (("slot id", [s.id for s in self.slots]), ("reference", [r for s in self.slots for r in s.refs])):
            dup = {x for x in items if items.count(x) > 1}
            if dup:
                raise ValueError(f"duplicate {what}: {', '.join(sorted(dup))}")
        for c in self.price.by_category:
            if c not in CATEGORIES:
                raise ValueError(f"price limit for unknown category {c!r}")
        return self


def _number(value, unit: str, where: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    q = parse(value, unit) if isinstance(value, str) else None
    if q is None or q.lo != q.hi:
        raise ValueError(f"{where}: cannot read {value!r} as a value in {unit or 'plain number'}")
    return q.lo


# -- filters -----------------------------------------------------------------
@dataclass
class Filter:
    label: str
    test: object
    closest: object = None  # (parts) -> text describing the nearest miss


def _param_filter(cat: str, c: Constraint) -> Filter:
    f = CATEGORIES[cat].fields[c.param]
    if f.unit is None:
        want = [w.lower() for w in (c.value if isinstance(c.value, list) else [str(c.value)])]
        exact = c.op != "contains"

        def text_ok(p: Part) -> bool:
            have = str(p.params.get(c.param, "")).lower()
            return bool(have) and any(have == w if exact else w in have for w in want)
        return Filter(str(c), text_ok)
    w = _number(c.value, f.unit, c.param)
    tol = max(abs(w) * 1e-6, 1e-18)

    def num_ok(p: Part) -> bool:
        v = p.params.get(c.param)
        return v is not None and (abs(v - w) <= tol if c.op == "=" else v >= w - tol if c.op == ">=" else v <= w + tol)

    def closest(parts):
        vals = [p.params[c.param] for p in parts if c.param in p.params]
        return f"closest available {c.param} is {fmt(min(vals, key=lambda v: abs(v - w)), f.unit)}" if vals else f"no part states {c.param}"
    return Filter(str(c), num_ok, closest)


def price_range(req: Request, s: Slot) -> tuple[Range, str]:
    if s.price:
        return s.price, "slot price"
    if s.category in req.price.by_category:
        return req.price.by_category[s.category], f"{s.category} price"
    r = req.price.per_part
    # A floor meant for main chips would rule out every resistor.
    return (Range(max=r.max), "part price") if CATEGORIES[s.category].generic else (r, "part price")


def filters(req: Request, s: Slot) -> list[Filter]:
    need = req.boards * len(s.refs)
    rate = req.costs.usd_cny
    out = [_param_filter(s.category, c) for c in s.need]
    if s.mpn:
        out.append(Filter(f"part number {s.mpn}", lambda p: p.mpn == s.mpn))
    if s.packages:
        out.append(Filter(f"package {'/'.join(s.packages)}", lambda p: p.package in s.packages))
    rng, label = price_range(req, s)

    def unit(p: Part) -> float:
        return p.unit_usd(p.billed(need)) * rate

    if rng.max is not None:
        out.append(Filter(f"{label} <= ¥{rng.max:g}", lambda p: unit(p) <= rng.max + 1e-9,
                          lambda ps: f"cheapest is ¥{min(map(unit, ps)):.4g}" if ps else ""))
    if rng.min is not None:
        out.append(Filter(f"{label} >= ¥{rng.min:g}", lambda p: unit(p) >= rng.min - 1e-9,
                          lambda ps: f"dearest is ¥{max(map(unit, ps)):.4g}" if ps else ""))
    out.append(Filter(f"stock >= {2 * need}", lambda p: p.stock >= max(2 * need, p.billed(need)),
                      lambda ps: f"largest stock is {max(p.stock for p in ps)}" if ps else ""))
    # Last, because it reads library files.
    out.append(Filter("verified KiCad symbol and footprint" if not s.symbol else f"maps to {s.symbol}",
                      lambda p: bool(m := mapping.lookup(p)) and (not s.symbol or m.symbol == s.symbol)))
    return out


@dataclass
class SlotReport:
    slot: Slot
    funnel: list[tuple[str, int]] = field(default_factory=list)
    candidates: list[Part] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)


def _blockers(parts: tuple[Part, ...], fs: list[Filter]) -> list[str]:
    """Smallest sets of limits whose removal would leave something to choose from."""
    for k in (1, 2, 3):
        found = []
        for drop in combinations(range(len(fs)), k):
            left = parts
            for i, f in enumerate(fs):
                if i not in drop:
                    left = [p for p in left if f.test(p)]
                    if not left:
                        break
            if left:
                notes = [n for i in drop if fs[i].closest and (n := fs[i].closest(left))]
                found.append(f"relax {' and '.join(repr(fs[i].label) for i in drop)}"
                             + (f" ({'; '.join(notes)})" if notes else "") + f": {len(left)} parts")
        if found:
            return found
    return ["no combination of up to three relaxed limits gives a match"]


_seen: dict[tuple, tuple] = {}  # design variants differ in one or two slots; the others need no second look


def examine(req: Request, s: Slot) -> SlotReport:
    parts = load(s.category)
    key = (s.model_dump_json(exclude={"id", "refs"}), len(s.refs), req.boards, req.costs.usd_cny, req.price.model_dump_json(exclude={"bom_max"}))
    hit = _seen.get(key)
    if hit is None or hit[0] is not parts:
        if len(_seen) > 500:
            _seen.clear()
        hit = _seen[key] = (parts, _examine(req, s, parts))
    old = hit[1]
    return SlotReport(s, list(old.funnel), list(old.candidates), list(old.blockers))


def _examine(req: Request, s: Slot, parts: tuple[Part, ...]) -> SlotReport:
    fs = filters(req, s)
    rep = SlotReport(s, [("in catalogue", len(parts))])
    left = parts
    for f in fs:
        left = [p for p in left if f.test(p)]
        rep.funnel.append((f.label, len(left)))
        if not left:
            rep.blockers = _blockers(parts, fs)
            break
    rep.candidates = list(left)
    return rep


# -- optimisation --------------------------------------------------------------
@dataclass
class Line:
    part: Part
    slots: list[Slot]
    refs: list[str]
    need: int
    billed: int
    unit_cny: float
    parts_cny: float  # whole order
    fee_cny: float
    mapped: mapping.Mapped
    notes: list[str]


@dataclass
class Result:
    ok: bool
    lines: list[Line] = field(default_factory=list)
    slots: list[SlotReport] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    per_board: float = 0.0
    optimal: bool = False


def _fee(req: Request, p: Part) -> float:
    return req.costs.feeder_fee_usd * req.costs.usd_cny if p.lib == "extended" else 0.0


def risks(p: Part, need: int, now: float) -> list[str]:
    out = []
    if p.stock < max(100, 10 * need):
        out.append(f"low stock ({p.stock})")
    age = (now - p.fetched) / 86400
    if age > STALE_DAYS:
        out.append(f"price is {age:.0f} days old")
    return out


def _solo_cost(req: Request, p: Part, need: int, fee: bool) -> float:
    q = p.billed(need)
    return p.unit_usd(q) * q * req.costs.usd_cny + (_fee(req, p) if fee else 0)


SCALE = 10 ** 6  # integer money unit: one millionth of a yuan


def _solve(req: Request, reps: list[SlotReport], pool: dict[Part, list[int]], now: float, stage_limits: dict, objective: str):
    m = cp_model.CpModel()
    x = {(i, p): m.new_bool_var(f"x{i}_{p.lcsc}") for p, slots in pool.items() for i in slots}
    for i in range(len(reps)):
        m.add_exactly_one(x[i, p] for p, slots in pool.items() if i in slots)
    cost, fees, risk, used_all = [], [], [], []
    for p, slots in pool.items():
        counts = {i: req.boards * len(reps[i].slot.refs) for i in slots}
        used = m.new_bool_var(f"u{p.lcsc}")
        m.add_max_equality(used, [x[i, p] for i in slots])
        used_all.append(used)
        top = p.billed(sum(counts.values()))
        qty = m.new_int_var(0, top, f"q{p.lcsc}")
        need = sum(n * x[i, p] for i, n in counts.items())
        # billed quantity = max(need + loss, minimum charge) when used, else 0
        m.add_max_equality(qty, [need + p.loss * used, p.min_charge * used])
        c = m.new_int_var(0, max(1, round(top * p.tiers[0].usd * req.costs.usd_cny * SCALE * 1.001) + 1), f"c{p.lcsc}")
        hits = []
        for k, t in enumerate(p.tiers):
            lo = 1 if k == 0 else t.qty
            hi = top if k == len(p.tiers) - 1 else p.tiers[k + 1].qty - 1
            if lo > top:
                break
            b = m.new_bool_var(f"t{p.lcsc}_{k}")
            hits.append(b)
            m.add(qty >= lo).only_enforce_if(b)
            m.add(qty <= hi).only_enforce_if(b)
            m.add(c == qty * round(t.usd * req.costs.usd_cny * SCALE)).only_enforce_if(b)
        m.add(sum(hits) == used)
        m.add(c == 0).only_enforce_if(used.negated())
        cost.append(c)
        fees.append(round(_fee(req, p) * SCALE) * used)
        if risks(p, min(counts.values()), now):
            risk.append(used)
    total = sum(cost) + (sum(fees) if req.price.include_feeder_fee else 0)
    exprs = {"risk": sum(risk) if risk else 0, "cost": total, "kinds": sum(used_all)}
    if stage_limits.get("budget") is not None:
        m.add(total <= stage_limits["budget"])
    for k in ("risk", "cost"):
        if k in stage_limits:
            m.add(exprs[k] <= stage_limits[k])
    m.minimize(exprs[objective])
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = 20
    s.parameters.num_workers = 8
    s.parameters.random_seed = 1
    st = s.solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    pick = {i: p for (i, p), v in x.items() if s.value(v)}
    return round(s.objective_value), pick, st == cp_model.OPTIMAL


def select(req: Request, now: float | None = None) -> Result:
    now = time.time() if now is None else now
    reps = [examine(req, s) for s in req.slots]
    res = Result(False, slots=reps)
    for r in reps:
        if not r.candidates:
            res.reasons.append(f"{r.slot.id} ({', '.join(r.slot.refs)}): nothing meets every limit. " + "; or ".join(r.blockers[:4]))
    if res.reasons:
        return res

    fee = req.price.include_feeder_fee
    keep: set[Part] = set()
    for r in reps:
        need = req.boards * len(r.slot.refs)
        by_cost = sorted(r.candidates, key=lambda p: (_solo_cost(req, p, need, fee), p.lcsc))
        keep.update(by_cost[:KEEP])
        keep.update([p for p in by_cost if not risks(p, need, now)][:KEEP])
    ok = [set(r.candidates) for r in reps]
    # Parts that could fill several slots are also ranked by the cost of filling all of them.
    shared: dict[tuple[int, ...], list[Part]] = {}
    for p in set().union(*ok):
        where = tuple(i for i, c in enumerate(ok) if p in c)
        if len(where) > 1:
            shared.setdefault(where, []).append(p)
    for where, ps in shared.items():
        need = req.boards * sum(len(reps[i].slot.refs) for i in where)
        keep.update(sorted(ps, key=lambda p: (_solo_cost(req, p, need, fee), p.lcsc))[:KEEP])
    # A part shortlisted for one slot may also serve another, which saves a feeder fee.
    pool = {p: [i for i, c in enumerate(ok) if p in c] for p in sorted(keep, key=lambda p: p.lcsc)}

    budget = None if req.price.bom_max is None else int(req.price.bom_max * req.boards * SCALE)
    lim: dict = {"budget": budget}
    first = _solve(req, reps, pool, now, lim, "risk")
    if first is None:
        cheapest = _solve(req, reps, pool, now, {}, "cost")
        if cheapest is None:
            res.reasons.append("solver found no assignment within its time limit")
            return res
        res.lines = _lines(req, reps, cheapest[1], now)
        low = cheapest[0] / SCALE / req.boards
        res.per_board = low
        worst = sorted(res.lines, key=lambda l: -(l.parts_cny + l.fee_cny * fee))[:3]
        res.reasons.append(
            f"budget ¥{req.price.bom_max:g} per board is too low: the cheapest valid choice costs ¥{low:.2f}, "
            f"¥{low - req.price.bom_max:.2f} more. Largest items: "
            + ", ".join(f"{'/'.join(l.refs)} ¥{(l.parts_cny + l.fee_cny * fee) / req.boards:.2f}" for l in worst))
        fees = sum(l.fee_cny for l in res.lines) * fee / req.boards
        if fees > 0:
            res.reasons.append(f"¥{fees:.2f} of that is feeder fees, which shrink per board when you order more than {req.boards}")
        return res
    lim["risk"] = first[0]
    second = _solve(req, reps, pool, now, lim, "cost")
    lim["cost"] = second[0]
    third = _solve(req, reps, pool, now, lim, "kinds")
    res.ok, res.optimal = True, first[2] and second[2] and third[2]
    res.lines = _lines(req, reps, third[1], now)
    res.per_board = sum(l.parts_cny + l.fee_cny * fee for l in res.lines) / req.boards
    # Recompute with plain arithmetic; the solver's own figure is not taken on trust.
    if abs(res.per_board * req.boards - second[0] / SCALE) > 0.01 or (budget and res.per_board > req.price.bom_max + 1e-6):
        raise RuntimeError(f"solver cost {second[0] / SCALE} disagrees with recomputed {res.per_board * req.boards}")
    return res


def _lines(req: Request, reps: list[SlotReport], pick: dict[int, Part], now: float) -> list[Line]:
    out = []
    for p in dict.fromkeys(pick[i] for i in sorted(pick)):
        slots = [reps[i].slot for i in sorted(pick) if pick[i] is p]
        refs = [r for s in slots for r in s.refs]
        need = req.boards * len(refs)
        q = p.billed(need)
        unit = p.unit_usd(q) * req.costs.usd_cny
        out.append(Line(p, slots, refs, need, q, unit, unit * q, _fee(req, p), mapping.lookup(p), risks(p, need, now)))
    return out
