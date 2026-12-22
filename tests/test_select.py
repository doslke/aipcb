"""Selection logic on a small made-up catalogue, including brute-force proof of optimality."""
import itertools
import random

import pytest

pytest.importorskip("ortools")
from aipcb.select import catalog, engine, mapping
from aipcb.select.catalog import CATEGORIES, Part, Tier, parse_price, read_params
from aipcb.select.engine import Costs, Request, select
from aipcb.select.units import fmt, parse

NOW = 1_800_000_000


@pytest.mark.parametrize("text,unit,lo,hi,cond", [
    ("10kΩ", "Ω", 1e4, 1e4, ""), ("10k\u2126", "Ω", 1e4, 1e4, ""), ("4.7µF", "F", 4.7e-6, 4.7e-6, ""), ("10mΩ", "Ω", 0.01, 0.01, ""),
    ("1MΩ", "Ω", 1e6, 1e6, ""), ("1.1V@(800mA)", "V", 1.1, 1.1, "800mA"), ("1.8V~2.4V", "V", 1.8, 2.4, ""), ("2~3.6V", "V", 2, 3.6, ""),
    ("±1%", "%", 1, 1, ""), ("-40℃~+125℃", "℃", -40, 125, ""), ("1/4W", "W", 0.25, 0.25, "")])
def test_quantities(text, unit, lo, hi, cond):
    q = parse(text, unit)
    assert (q.lo, q.hi) == (pytest.approx(lo), pytest.approx(hi)) and q.cond == cond


@pytest.mark.parametrize("text", ["", None, "3.3V, 1.8V", "10kV", "abc", "5", "3V~1V", "~5V"])
def test_ambiguous_quantities_are_rejected(text):
    assert parse(text, "V" if text != "10kV" else "Ω") is None


def test_fmt():
    assert [fmt(v, "F") for v in (1e-5, 4.7e-12, 1e-7)] == ["10uF", "4.7pF", "100nF"]


def test_prices():
    t = parse_price("1-9:1.5,10-99:1.2,100-:1")
    p = part(1, tiers=t)
    assert [p.unit_usd(q) for q in (1, 9, 10, 99, 100, 5000)] == [1.5, 1.5, 1.2, 1.2, 1, 1]
    for bad in ("", "x", "1-9:0", "10-:1,1-9:2"):
        with pytest.raises(ValueError):
            parse_price(bad)


def test_implausible_or_missing_values_are_flagged():
    cat = CATEGORIES["resistor"]
    ok = {"Resistance": "1kΩ", "Power(Watts)": "100mW", "Tolerance": "±1%"}
    assert read_params(cat, ok)[1] == []
    assert "power" in read_params(cat, ok | {"Power(Watts)": "100MW"})[1][0]
    assert "missing" in read_params(cat, {k: v for k, v in ok.items() if k != "Tolerance"})[1][0]


def part(lcsc, usd=1.0, r=1000.0, stock=10 ** 6, lib="basic", tiers=None, charge=0, loss=0, cat="resistor", age=1, tol=1.0, mpn=None):
    params = {"resistance": r, "power": 0.1, "tolerance": tol} if cat == "resistor" else {"vout": 3.3, "iout": 1.0, "vin_max": 12.0}
    return Part(lcsc, cat, mpn or f"P{lcsc}", "ACME", "0603", 2, lib, stock, tiers or (Tier(1, usd),), charge, loss, NOW - age * 86400, "", params)


@pytest.fixture
def shop(monkeypatch):
    stock: dict[str, tuple] = {}
    monkeypatch.setattr(engine, "load", lambda c: tuple(stock.get(c, ())))
    monkeypatch.setattr(mapping, "lookup", lambda p: mapping.Mapped("Device:R", "x:y") if p.mpn != "UNMAPPED" else None)
    return stock


def request(slots, boards=1, price=None, fee=3.0):
    return Request(name="t", boards=boards, costs=Costs(usd_cny=1, feeder_fee_usd=fee), price=price or {}, slots=slots)


def slot(id, ref, cat="resistor", need=(), **kw):
    refs = ref if isinstance(ref, list) else [ref]
    return {"id": id, "refs": refs, "category": cat, "need": [dict(zip(("param", "op", "value"), n)) for n in need], **kw}


def test_picks_cheapest_including_feeder_fee(shop):
    shop["resistor"] = (part(1, 0.10, lib="extended"), part(2, 0.50), part(3, 0.90))
    assert select(request([slot("a", "R1")]), NOW).lines[0].part.lcsc == 2
    assert select(request([slot("a", "R1")], boards=1000), NOW).lines[0].part.lcsc == 1
    assert select(request([slot("a", "R1")], price={"include_feeder_fee": False}), NOW).lines[0].part.lcsc == 1


def test_shares_a_part_between_slots_to_save_a_fee(shop):
    shop["resistor"] = (part(1, 0.10, tol=5, lib="extended"), part(2, 0.30, tol=1, lib="extended"))
    res = select(request([slot("loose", "R1"), slot("tight", "R2", need=[("tolerance", "<=", "1%")])]), NOW)
    assert [l.part.lcsc for l in res.lines] == [2] and res.lines[0].refs == ["R1", "R2"]


def test_loss_and_minimum_charge(shop):
    shop["resistor"] = (part(1, charge=20, loss=10),)
    assert select(request([slot("a", "R1")], boards=5), NOW).lines[0].billed == 20
    assert select(request([slot("a", "R1")], boards=50), NOW).lines[0].billed == 60


def test_repeated_questions_are_answered_from_memory_and_correctly(shop, monkeypatch):
    fixed = tuple(part(k, usd=0.1 * k, stock=10 ** k) for k in range(1, 8))
    monkeypatch.setattr(engine, "load", lambda c: fixed)
    monkeypatch.setattr(engine, "_seen", {})
    work = []
    real = engine._examine
    monkeypatch.setattr(engine, "_examine", lambda *a: work.append(1) or real(*a))
    names = lambda boards=1, **price: [p.lcsc for p in engine.examine(request([slot("a", "R1")], boards=boards, price=price or None), engine.Slot(**slot("a", "R1"))).candidates]
    first = names()
    engine.examine(request([slot("a", "R1")]), engine.Slot(**slot("other", "R9"))).candidates.clear()  # a caller may change what it gets
    assert names() == first and len(work) == 1
    assert names(boards=5000) != first and names(per_part={"max": 0.35}) == [1, 2, 3] and len(work) == 3  # quantity and price are part of the question


def test_price_scopes(shop):
    shop["resistor"], shop["ldo"] = (part(1, 0.01),), (part(2, 0.5, cat="ldo"), part(3, 4.0, cat="ldo"))
    both = [slot("r", "R1"), slot("u", "U1", "ldo")]
    res = select(request(both, price={"per_part": {"min": 1, "max": 5}}), NOW)
    assert {l.part.lcsc for l in res.lines} == {1, 3}  # the floor skips generic parts
    res = select(request(both, price={"per_part": {"min": 1}, "by_category": {"ldo": {"max": 1}}}), NOW)
    assert {l.part.lcsc for l in res.lines} == {1, 2}  # narrower scope replaces the global one
    both[1]["price"] = {"min": 3}
    assert {l.part.lcsc for l in select(request(both, price={"by_category": {"ldo": {"max": 1}}}), NOW).lines} == {1, 3}


def test_unmapped_and_low_stock_parts_are_not_used(shop):
    shop["resistor"] = (part(1, 0.01, mpn="UNMAPPED"), part(2, 0.02, stock=15), part(3, 0.5))
    assert select(request([slot("a", "R1")], boards=10), NOW).lines[0].part.lcsc == 3


def test_prefers_fresh_well_stocked_parts_and_says_so_when_it_cannot(shop):
    shop["resistor"] = (part(1, 0.01, age=300), part(2, 0.5))
    assert select(request([slot("a", "R1")]), NOW).lines[0].part.lcsc == 2
    shop["resistor"] = (part(1, 0.01, age=300, stock=50),)
    notes = select(request([slot("a", "R1")]), NOW).lines[0].notes
    assert any("stock" in n for n in notes) and any("300 days" in n for n in notes)


def test_explains_which_limit_blocks(shop):
    shop["resistor"] = (part(1, 2.0), part(2, 3.0))
    res = select(request([slot("a", "R1")], price={"per_part": {"max": 1.5}}), NOW)
    assert not res.ok and "part price <= ¥1.5" in res.reasons[0] and "cheapest is ¥2" in res.reasons[0]
    res = select(request([slot("a", "R1", need=[("resistance", "=", "2kΩ")])], price={"per_part": {"max": 1.5}}), NOW)
    assert " and " in res.reasons[0]  # two limits have to give way together


def test_explains_budget_gap(shop):
    shop["resistor"] = (part(1, 2.0), part(2, 3.0))
    res = select(request([slot("a", "R1")], price={"bom_max": 1.25}), NOW)
    assert not res.ok and "costs ¥2.00, ¥0.75 more" in res.reasons[0]
    assert select(request([slot("a", "R1")], price={"bom_max": 2.0}), NOW).ok  # exactly on budget is fine


@pytest.mark.parametrize("change,msg", [
    ({"category": "resistr"}, "unknown category"), ({"need": [("ohms", "=", "1kΩ")]}, "no parameter"), ({"need": [("resistance", "=", "1kV")]}, "cannot read"),
    ({"need": [("resistance", "contains", "1k")]}, "is a number"), ({"price": {"min": 2, "max": 1}}, "min above max"), ({"packge": ["0603"]}, "packge")])
def test_bad_requests_are_refused(change, msg):
    args = {"id": "a", "ref": "R1", "cat": change.pop("category", "resistor"), "need": change.pop("need", ())} | change
    with pytest.raises(ValueError, match=msg):
        request([slot(**args)])


def brute_force(req, shop):
    """Every assignment, costed with plain arithmetic."""
    options = [[p for p in shop[s.category] if all(f.test(p) for f in engine.filters(req, s))] for s in req.slots]
    best = None
    for combo in itertools.product(*options):
        need: dict = {}
        for s, p in zip(req.slots, combo):
            need[p] = need.get(p, 0) + req.boards * len(s.refs)
        cost = 0.0
        for p, n in need.items():
            q = max(n + p.loss, p.min_charge)
            cost += q * [t.usd for t in p.tiers if q >= t.qty or t is p.tiers[0]][-1] + (req.costs.feeder_fee_usd if p.lib == "extended" else 0)
        best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("seed", range(25))
def test_optimum_matches_brute_force(shop, seed):
    rnd = random.Random(seed)
    parts = []
    for i in range(1, 8):
        a = round(rnd.uniform(0.05, 2), 4)
        tiers = (Tier(1, a), Tier(rnd.randint(5, 30), round(a * 0.7, 4)), Tier(rnd.randint(40, 90), round(a * 0.4, 4)))
        parts.append(part(i, tiers=tiers, lib=rnd.choice(["basic", "preferred", "extended"]), charge=rnd.choice([0, 5, 20]), loss=rnd.choice([0, 2, 10]), tol=rnd.choice([1, 5])))
    shop["resistor"] = tuple(parts + [part(99, 5.0)])
    slots = [slot(f"s{k}", [f"R{k}{j}" for j in range(rnd.randint(1, 3))], need=[("tolerance", "<=", rnd.choice(["1%", "5%"]))]) for k in range(4)]
    req = request(slots, boards=rnd.choice([1, 5, 20]))
    want = brute_force(req, shop)
    res = select(req, NOW)
    assert res.ok and res.optimal and res.per_board * req.boards == pytest.approx(want, abs=1e-3)
    tight = request(slots, boards=req.boards, price={"bom_max": want / req.boards * 0.99})
    assert not select(tight, NOW).ok


# -- against the real snapshot ------------------------------------------------
real = pytest.mark.skipif(not (catalog.RAW.exists() or catalog.DB.exists()), reason="parts snapshot not downloaded")


@real
def test_catalogue_agrees_with_part_number_codes():
    from aipcb.select.mpn_check import audit
    for cat, (parts, values, bad) in audit().items():
        assert parts > 1000 and not bad  # contradicting parts are dropped on load


@real
@pytest.mark.parametrize("mpn,package,ok", [("AMS1117-3.3", "SOT-223", True), ("AMS1117-3.3", "SOT-89-3", False)])
def test_same_number_in_another_package_is_not_mapped(mpn, package, ok):
    p = next(p for p in catalog.load("ldo") if p.mpn == mpn)
    from dataclasses import replace
    assert (mapping.explain(replace(p, package=package))[0] is not None) == ok


@real
def test_priced_build_end_to_end(tmp_path):
    import csv
    from pathlib import Path
    from aipcb.cli import main
    ex = Path(__file__).parent.parent / "examples"
    assert main(["build", str(ex / "usb_led.py"), "--parts", str(ex / "usb_led.parts.json"), "-o", str(tmp_path)]) == 0
    rows = list(csv.DictReader(open(tmp_path / "production" / "usb_led-bom.csv", encoding="utf-8-sig")))
    assert len(rows) == 7 and all(r["LCSC Part #"].startswith("C") for r in rows)
