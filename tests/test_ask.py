"""The whole model-driven flow with a scripted model that also makes things up."""
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("ortools")
from aipcb import config
from aipcb.select import catalog

try:
    config.kicad_root(), config.freerouting()
except config.ToolMissing:
    pytest.skip("KiCad or Freerouting not installed", allow_module_level=True)
if not (catalog.RAW.exists() or catalog.DB.exists()):
    pytest.skip("parts snapshot not downloaded", allow_module_level=True)

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench")]
import faults
from fake_llm import FakeLLM

from aipcb.cli import main
from aipcb.design.compose import compose
from aipcb.design.modules import MODULES
from aipcb.llm import architect as A
from aipcb.llm import client as C
from aipcb.review import review as R
from aipcb.review import sheets
from aipcb.select.engine import Costs

REQUEST = "做一个 USB-C 供电的温度计，用 STM32，带一个红色指示灯，做 50 块，每块物料不超过 40 元。"
NONE = dict.fromkeys(A.Params.model_fields)


def draft(**change):
    block = lambda id, module, **p: {"id": id, "module": module, "params": NONE | p, "why": "x"}
    d = {"possible": True, "reason": "", "questions": [], "assumptions": ["温度传感器用 I2C"], "name": "thermo", "boards": 50, "price_part_min": None, "price_part_max": None, "price_bom_max": 40, "price_kinds": [],
         "evidence": [{"field": "price.bom_max", "quote": "每块物料不超过 40 元"}, {"field": "boards", "quote": "做 50 块"}], "ambient_max": 45, "width": None, "height": None, "sides": [], "loads": [],
         "blocks": [block("usb", "usb_c_sink", i_max=0.2), block("reg", "ldo"), block("mcu", "stm32_min", chip="STM32G030F6"), block("sense", "i2c_sensor", chip="TMP102", pullups=True, humidity=False),
                    block("lamp", "led", color="Red"), block("swd", "header", pins=["VREF", "SWDIO", "SWCLK", "GND"])],
         "nets": [{"name": n, "ports": p} for n, p in {"VUSB": ["usb.out", "reg.in"], "+3V3": ["reg.out", "mcu.vdd", "sense.vdd", "swd.VREF"], "SDA": ["mcu.PB7/PB8", "sense.sda"],
                  "SCL": ["mcu.PB3/PB4/PB5/PB6", "sense.scl"], "LAMP": ["mcu.PA4", "lamp.a"], "SWDIO": ["mcu.PA13", "swd.SWDIO"], "SWCLK": ["mcu.PA14/PA15", "swd.SWCLK"]}.items()]}
    return d | change


def nets(d, **change):
    return d | {"nets": [{"name": n["name"], "ports": change.get(n["name"].replace("+", ""), n["ports"])} for n in d["nets"]]}


def walked(r):
    want = re.search(r"exactly these nets: (.*)", r["messages"][1]["content"])[1].split(", ")
    return {"nets": [{"net": n, "purpose": "p", "effect": "fine", "sound": True} for n in want], "findings": []}


def task(r):
    s = r["messages"][0]["content"]
    return "architect" if s.startswith("You design small") else "tune" if s.startswith("You improve a finished") else "review" if s.startswith("You review") else "refute"


@pytest.fixture
def serve(monkeypatch, tmp_path):
    made = []

    def start(answers):
        f = FakeLLM(answers)
        made.append(f)
        monkeypatch.setenv(C.KEY, "sk-secret-123456")
        monkeypatch.setenv(C.URL, f.url)
        return f, C.Client(C.Config(cache=tmp_path / "cache", limit_cny=50))
    yield start
    for f in made:
        f.close()


# -- request to design -----------------------------------------------------------------
def test_library_text_matches_the_blocks():
    assert set(A.PARAMS) == set(MODULES)
    for m, ps in A.PARAMS.items():
        assert set(ps) <= set(A.Params.model_fields)
        assert ("chip" in ps) == bool(MODULES[m].choices)


def test_faults_go_back_until_the_design_passes(serve):
    tries = [nets(draft(), SDA=["mcu.PA5", "sense.sda"]), draft()]  # first: I2C on a pin that has none
    f, c = serve(lambda r: tries.pop(0))
    p = A.plan(c, REQUEST, Costs(usd_cny=6.7))
    assert p.status == "ok" and p.best.ok and len(p.rounds) == 2
    assert "ER25" in p.rounds[0]["problems"][0] and "ER25" in f.requests[1]["messages"][1]["content"]


def test_invented_wishes_are_sent_back(serve):
    lie = draft(price_bom_max=25, evidence=[{"field": "price.bom_max", "quote": "每块不超过 25 元"}])
    tries = [lie, draft()]
    _, c = serve(lambda r: tries.pop(0))
    p = A.plan(c, REQUEST, Costs(usd_cny=6.7))
    assert "does not contain" in p.rounds[0]["problems"][0] and p.spec.price.bom_max == 40


def test_stubborn_model_ends_in_failure(serve):
    f, c = serve(lambda r: nets(draft(), SDA=["mcu.PA5", "sense.sda"]))
    p = A.plan(c, REQUEST, Costs(usd_cny=6.7), rounds=3)
    assert p.status == "failed" and p.best is None and "ER25" in p.message


def test_impossible_and_unclear_requests_stop(serve):
    _, c = serve(lambda r: draft(possible=False, reason="市电不支持"))
    assert A.plan(c, "220V 开关电源", Costs(usd_cny=6.7)).status == "impossible"
    _, c = serve(lambda r: draft(questions=["要测湿度吗？"]))
    assert A.plan(c, REQUEST + " ", Costs(usd_cny=6.7)).message == "要测湿度吗？"


def test_parameters_of_other_blocks_are_refused():
    d = A.Draft.model_validate(draft())
    d.blocks[1].params.vout = 5.0
    with pytest.raises(ValueError, match="no parameter vout"):
        A.to_spec(d, Costs(usd_cny=6.7))


def test_humidity_is_not_dropped_for_a_cheaper_sensor(serve):
    ask = REQUEST.replace("温度计", "温湿度计").replace("40", "80")
    base = draft(price_bom_max=80, evidence=[{"field": "price.bom_max", "quote": "每块物料不超过 80 元"}])
    wet = json.loads(json.dumps(base))
    wet["blocks"][3]["params"] |= {"chip": None, "humidity": True}
    tries = [base, wet]
    _, c = serve(lambda r: tries.pop(0))
    p = A.plan(c, ask, Costs(usd_cny=6.7))
    assert "humidity" in p.rounds[0]["problems"][0] and p.status == "ok" and p.best.choice["sense"] in ("SHT30", "SHT40")
    base["blocks"][3]["params"] |= {"chip": "TMP102", "humidity": True}
    with pytest.raises(ValueError, match="does not measure humidity"):
        A.judge(A.to_spec(A.Draft.model_validate(base), Costs(usd_cny=6.7)))


def test_sensor_must_say_whether_humidity_matters():
    d = A.Draft.model_validate(draft())
    d.blocks[3].params.humidity = None
    with pytest.raises(ValueError, match="set humidity"):
        A.to_spec(d, Costs(usd_cny=6.7))


def test_board_budget_read_as_part_price_is_sent_back(serve):
    wrong = draft(price_part_max=40, price_bom_max=None, boards=5, evidence=[{"field": "price", "quote": "每块物料不超过 40 元"}])
    ask = REQUEST.replace("做 50 块，", "")
    tries = [wrong, draft(boards=5, evidence=[{"field": "price", "quote": "每块物料不超过 40 元"}])]
    f, c = serve(lambda r: tries.pop(0) if tries else draft(possible=False, reason="预算不够"))
    p = A.plan(c, ask, Costs(usd_cny=6.7))
    assert "limits each component" in p.rounds[0]["problems"][0] and "too low" in p.rounds[1]["problems"][0] and p.status == "impossible"
    assert not A.check_coverage(A.Draft.model_validate(wrong), "每个元件不超过 40 元", p.attempts[0] if p.attempts else None)


def test_a_price_the_user_named_cannot_be_dropped():
    d = A.Draft.model_validate(draft(price_bom_max=None))
    assert "names a price of 40" in A.check_coverage(d, REQUEST, None)[0]
    assert not A.check_coverage(A.Draft.model_validate(draft()), REQUEST + "不需要测湿度", None)


def test_defaults_are_not_bent_to_fit_a_budget():
    ask = REQUEST.replace("做 50 块，", "")
    assert "boards = 50" in A.check_coverage(A.Draft.model_validate(draft()), ask, None)[0]
    assert not A.check_coverage(A.Draft.model_validate(draft(boards=5)), ask, None)
    assert not A.check_coverage(A.Draft.model_validate(draft()), ask + "做五十块", None)
    assert "ambient_max = 25" in A.check_coverage(A.Draft.model_validate(draft(ambient_max=25)), REQUEST, None)[0]


def test_header_needs_a_ground_pin():
    d = A.Draft.model_validate(draft())
    d.blocks[5].params.pins = ["VREF", "SWDIO", "SWCLK"]
    with pytest.raises(ValueError, match="no GND pin"):
        compose(A.to_spec(d, Costs(usd_cny=6.7)), {"reg": "AP2112K-3.3", "mcu": "STM32G030F6", "sense": "TMP102"})


# -- review -------------------------------------------------------------------------------
def claim(**kw):
    return {"title": "t", "severity": "serious", "confidence": "high", "refs": ["U1"], "nets": [], "mechanism": "m", "symptom": "s", "fix": "f",
            "evidence": [{"kind": "design", "part": None, "page": None, "quote": "x"}]} | kw


@pytest.fixture
def paper(monkeypatch, tmp_path):
    """One small datasheet for every part."""
    import pymupdf
    d = pymupdf.open()
    for t in ("Cover", "Absolute maximum ratings. Supply voltage 6.5 V. Exceeding this may damage the device."):
        d.new_page().insert_text((50, 80), t)
    f = tmp_path / "x.pdf"
    d.save(f)
    monkeypatch.setattr(sheets, "fetch", lambda p: f)
    return f


def test_made_up_findings_never_reach_the_second_model(serve, paper):
    quote = {"kind": "datasheet", "part": "U1", "page": 2, "quote": "Supply voltage 6.5 V"}
    findings = [claim(title="ghost part", refs=["U77"]), claim(title="ghost net", nets=["+12V"]), claim(title="no evidence", evidence=[]),
                claim(title="false quote", evidence=[quote | {"quote": "Supply voltage 60 V is acceptable"}]), claim(title="real", evidence=[quote]), claim(title="weak", confidence="low")]
    sent = []

    def answers(r):
        if task(r) == "review":
            return {"findings": findings}
        sent.append(re.search(r'"title": "(.*?)"', r["messages"][1]["content"])[1])
        return {"verdict": "confirmed", "reasoning": "holds", "decisive_test": ""}
    f, c = serve(answers)
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    state = {i.claim.title: i.status for i in r.items}
    assert state == {"ghost part": "rejected", "ghost net": "rejected", "no evidence": "rejected", "false quote": "rejected", "real": "confirmed", "weak": "unproven"}
    assert sorted(sent) == ["real", "weak"] and [i.claim.title for i in r.blocking] == ["real"]
    assert {q["model"] for q in f.requests if task(q) == "review"} == {"deepseek-v4-pro"} and {q["model"] for q in f.requests if task(q) == "refute"} == {"qwen4-max"}


def test_a_label_after_the_reference_does_not_cost_the_finding(serve, paper):
    # The first real review wrote "U1 USBLC6-2SC6" and left words out of its quotation; all of it was thrown away.
    ev = {"kind": "datasheet", "part": "U1 USBLC6-2SC6", "page": 2, "quote": "Absolute maximum ratings … may damage the device"}
    good, bad = claim(title="label", refs=["U1 (USBLC6-2SC6)"], evidence=[ev]), claim(title="invented", evidence=[ev | {"quote": "Absolute maximum ratings … may be exceeded"}])
    _, c = serve(lambda r: {"findings": [good, bad]} if task(r) == "review" else {"verdict": "confirmed", "reasoning": "r", "decisive_test": ""})
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    assert {i.claim.title: i.status for i in r.items} == {"label": "confirmed", "invented": "rejected"} and r.items[0].claim.refs == ["U1"]


def test_a_sentence_in_place_of_a_reference_is_read(serve, paper):
    """A serious finding was once dropped unseen because its list of parts held "FB is pin 1 of U1; 3V3 net includes L1.2"."""
    good = claim(title="prose", refs=["FB is pin 1 of U1; the net includes C1.2"], nets=["the +3V3 rail"])
    bad = claim(title="invented", refs=["FB is pin 1 of U77"])
    _, c = serve(lambda r: {"findings": [good, bad]} if task(r) == "review" else {"verdict": "confirmed", "reasoning": "r", "decisive_test": ""})
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    assert {i.claim.title: i.status for i in r.items} == {"prose": "confirmed", "invented": "rejected"}
    assert r.items[0].claim.refs == ["C1", "U1"] and r.items[0].claim.nets == ["+3V3"]


def test_a_bad_quote_is_struck_out_but_the_finding_goes_on(serve, paper):
    ev = {"kind": "datasheet", "part": "U1", "page": 2, "quote": "Absolute Maximum Ratings: Supply Voltage 6.5 V"}  # heading and value joined
    sent = []

    def answers(r):
        if task(r) == "review":
            return {"findings": [claim(title="stands", evidence=[ev, {"kind": "design", "part": None, "page": None, "quote": "D1 clamps at 10.5 V"}])]}
        sent.append(r["messages"][1]["content"])
        return {"verdict": "confirmed", "reasoning": "r", "decisive_test": ""}
    _, c = serve(answers)
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    assert [i.status for i in r.items] == ["confirmed"] and [e.kind for e in r.items[0].claim.evidence] == ["design"]
    assert "struck out" in sent[0] and "do not rely" in sent[0]


def test_one_fault_seen_twice_is_checked_once(serve, paper):
    asked = []

    def answers(r):
        if task(r) == "review":
            return {"findings": [claim(title="a", refs=["U1", "C1"]), claim(title="b", refs=["C1", "U2"]), claim(title="minor first", refs=["C2"], severity="minor"),
                                 claim(title="serious second", refs=["C2"]), claim(title="other", refs=["C3"])]}
        asked.append(re.search(r'"title": "(.*?)"', r["messages"][1]["content"])[1])
        return {"verdict": "refuted" if asked[-1] == "other" else "confirmed", "reasoning": "r", "decisive_test": ""}
    _, c = serve(answers)
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    assert {i.claim.title: i.status for i in r.items} == {"a": "confirmed", "b": "repeated", "serious second": "confirmed", "minor first": "repeated", "other": "rejected"}
    assert sorted(asked) == ["a", "other", "serious second"]


def test_pins_that_share_a_pad_answer_to_either_name(serve):
    d = nets(draft(), SWCLK=["mcu.PA14", "swd.SWCLK"], SDA=["mcu.PB7", "sense.sda"])
    at, best = A.judge(A.to_spec(A.Draft.model_validate(d), Costs(usd_cny=6.7)))
    assert best and best.ok
    d = nets(draft(), SCL=["mcu.PB3", "sense.scl"], LAMP=["mcu.PB6", "lamp.a"])  # two names of one pad on two nets
    at, best = A.judge(A.to_spec(A.Draft.model_validate(d), Costs(usd_cny=6.7)))
    assert best is None and "is on both" in at[0].problem


def test_small_change_counts_as_money():
    assert A.money("电阻每个不超过 2 毛钱，电容五角以内，整板 45 元") == [45, 0.2, 0.5]
    cap = [{"what": "resistor", "min": None, "max": 0.2}]
    d = A.Draft.model_validate(draft(price_kinds=cap, evidence=draft()["evidence"] + [{"field": "p", "quote": "2 毛钱"}]))
    ask = REQUEST + "电阻每个不超过 2 毛钱"
    assert not A.check_coverage(d, ask, None) and not A.check_evidence(d, ask)
    assert "names a price of 0.2" in A.check_coverage(A.Draft.model_validate(draft()), ask, None)[0]


def test_different_places_must_reach_the_layout():
    ask = "I need a board that reads temperature at two different places."
    two = draft(boards=5, price_bom_max=None, evidence=[])
    two["blocks"].append({"id": "sense2", "module": "i2c_sensor", "params": NONE | {"chip": "TMP102", "address": "high", "pullups": False, "humidity": False}, "why": "x"})
    look = lambda text, **k: A.check_coverage(A.Draft.model_validate(two | k), text, None)
    side = lambda a, b: [{"block": "sense", "side": a}, {"block": "sense2", "side": b}]
    assert "different places" in look(ask)[0] and "different places" in look(ask, sides=side("left", "left"))[0]
    assert look(ask, sides=side("left", "right")) == [] and look("两个温度传感器", sides=[]) == []
    assert "different places" in look("两个温度传感器分别放在板子两边")[0]


def test_price_limit_for_one_kind_of_part():
    ask = REQUEST + "单片机不超过 5 元"
    d = A.Draft.model_validate(draft())
    assert "names a price of 5" in A.check_coverage(d, ask, None)[0]
    d = A.Draft.model_validate(draft(price_kinds=[{"what": "processor", "min": None, "max": 5}, {"what": "resistor", "min": None, "max": 1}],
                                     evidence=[{"field": "p", "quote": "单片机不超过 5 元"}, {"field": "p", "quote": "不超过 40 元"}, {"field": "b", "quote": "做 50 块"}]))
    assert not A.check_coverage(d, ask, None) and any("resistor = 1 is not backed" in x for x in A.check_evidence(d, ask))
    spec = A.to_spec(d, Costs(usd_cny=6.7))
    assert spec.chip_price["mcu"].max == 5 and spec.price.by_category["resistor"].max == 1
    at, best = A.judge(spec)
    assert best is None and "slot price" in at[0].problem


def test_refuted_and_minor_findings_do_not_block(serve, paper):
    verdicts = {"a": "refuted", "b": "confirmed", "c": "uncertain"}

    def answers(r):
        if task(r) == "review":
            return {"findings": [claim(title="a"), claim(title="b", severity="minor"), claim(title="c")]}
        return {"verdict": verdicts[re.search(r'"title": "(.*?)"', r["messages"][1]["content"])[1]], "reasoning": "r", "decisive_test": "t"}
    _, c = serve(answers)
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    assert not r.blocking and [i.status for i in r.items] == ["rejected", "confirmed", "unproven"]


def test_failed_topic_makes_the_review_incomplete(serve, paper, tmp_path):
    _, c = serve(lambda r: (400, "down") if "Topic for this pass.\nq" in r["messages"][1]["content"] else {"findings": []})
    r = R.review(c, faults.board("usb_meter"), {"power": "p", "signals": "q"})
    assert not r.complete and len(r.problems) == 1
    R.write(r, tmp_path, "x")
    assert "not complete" in (tmp_path / "x.md").read_text(encoding="utf-8")


def test_net_figures_are_right():
    import review_sense
    b = faults.board("sensor_node")
    review_sense.plant(b)
    faults.add_resistor(b, 10e3, "MCU_EN", "GND")
    b.refresh()
    t = R.net_facts(b)
    line = lambda n: next(l for l in t.splitlines() if l.startswith(f"- {n}:"))
    assert "100nF to ground" in line("USB_DP") and "no resistor sets its level" in line("USB_DP")
    assert "time constant 470us" in line("SCL") and "in series to SDA" in line("SCL")
    assert "at rest 1.65 V through 5kohm" in line("MCU_EN")
    assert {l[2:].partition(":")[0] for l in t.splitlines()[1:]} == set(R.signals(b))


def test_every_net_must_be_answered(serve, paper):
    b = faults.board("usb_meter")
    names = R.signals(b)
    asked = []

    def answers(r):
        if task(r) != "review":
            return {"verdict": "confirmed", "reasoning": "r", "decisive_test": ""}
        want = re.search(r"exactly these nets: (.*)", r["messages"][1]["content"])[1].split(", ")
        asked.append(want)
        give = want[:-2] if len(asked) == 1 else want  # the first answer skips two nets
        return {"nets": [{"net": n, "purpose": "p", "effect": "loaded too much", "sound": n != names[0]} for n in give], "findings": []}
    _, c = serve(answers)
    r = R.review(c, b, {"nets": "n"})
    assert asked == [names, names[-2:]] and r.complete
    assert [(i.claim.nets, i.status) for i in r.items] == [([names[0]], "confirmed")]  # unsound without a finding still counts
    _, c = serve(lambda r: {"nets": [], "findings": []})
    r = R.review(c, faults.board("sensor_node"), {"nets": "n"})
    assert not r.complete and "no answer for" in r.problems[0]


def test_missing_second_opinion_makes_the_review_incomplete(serve, paper):
    # The account ran out of credit between the two questions, and the review was taken as finished.
    _, c = serve(lambda r: {"findings": [claim()]} if task(r) == "review" else (400, "Access denied, see error-code#overdue-payment"))
    r = R.review(c, faults.board("usb_meter"), {"power": "p"})
    assert not r.complete and "no credit left" in r.problems[0] and r.items[0].status == "unproven"


def test_reviewer_is_not_told_the_reasons():
    t = R.design_text(faults.board("usb_meter"))
    assert "U1" in t and "+3V3" in t and "chosen" not in t and "why" not in t


# -- everything -------------------------------------------------------------------------------
def test_ask_end_to_end(serve, tmp_path, capsys):
    steps = [{"problem": "detour", "action": "reroute", "net": "NOPE", "through": [], "avoid": [], "side": "any", "ref": None, "x": None, "y": None, "rot": None},
             {"problem": "swap", "action": "move", "net": None, "through": [], "avoid": [], "side": "any", "ref": "R1", "x": 1.0, "y": 1.0, "rot": 0},
             {"problem": "fine now", "action": "stop", "net": None, "through": [], "avoid": [], "side": "any", "ref": None, "x": None, "y": None, "rot": None}]

    def answers(r):
        t = task(r)
        if t == "tune":
            assert sum(p["type"] == "image_url" for p in r["messages"][1]["content"]) == 2
            return steps.pop(0)
        if t == "review" and "exactly these nets" in r["messages"][1]["content"]:
            return walked(r)
        return {"architect": draft(), "review": {"findings": []}, "refute": {}}[t]
    f, _ = serve(answers)
    import os
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        code = main(["ask", REQUEST, "-o", str(tmp_path / "out"), "--limit", "50"])
    finally:
        os.chdir(old)
    text = capsys.readouterr().out
    assert code == 0, text
    out = tmp_path / "out"
    assert (out / "production" / "thermo-gerber.zip").exists() and (out / "review_board.md").exists()
    assert "温度传感器用 I2C" in (out / "request.md").read_text(encoding="utf-8")
    lay = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    mine = [s for s in lay["tuning"] if s["source"] == "model"]
    assert len(mine) == 2 and not any(s["kept"] for s in mine) and "fine now" in lay["tuning_ended"]
    assert "secret" not in "".join(p.read_text(encoding="utf-8", errors="ignore") for p in out.rglob("*.jsonl"))


def test_confirmed_fault_withholds_production_files(serve, tmp_path, capsys, paper):
    def answers(r):
        t = task(r)
        if t == "architect":
            return draft()
        if t == "review" and "exactly these nets" in r["messages"][1]["content"]:
            return walked(r)
        if t == "review":
            return {"findings": [claim(title="regulator will fail", refs=["U1"])] if "Topic for this pass.\nPower" in r["messages"][1]["content"] else []}
        return {"verdict": "confirmed", "reasoning": "yes", "decisive_test": ""}
    serve(answers)
    import os
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        code = main(["ask", REQUEST, "-o", str(tmp_path / "out"), "--limit", "50"])
    finally:
        os.chdir(old)
    text = capsys.readouterr().out
    assert code == 1 and "regulator will fail" in text and "revising the design" in text
    assert not (tmp_path / "out" / "production").exists()
