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
    d = {"possible": True, "reason": "", "questions": [], "assumptions": ["温度传感器用 I2C"], "name": "thermo", "boards": 50, "price_part_min": None, "price_part_max": None, "price_bom_max": 40,
         "evidence": [{"field": "price.bom_max", "quote": "每块物料不超过 40 元"}, {"field": "boards", "quote": "做 50 块"}], "ambient_max": 40, "width": None, "height": None, "sides": [], "loads": [],
         "blocks": [block("usb", "usb_c_sink", i_max=0.2), block("reg", "ldo"), block("mcu", "stm32_min", chip="STM32G030F6"), block("sense", "i2c_sensor", chip="TMP102", pullups=True),
                    block("lamp", "led", color="Red"), block("swd", "header", pins=["VREF", "SWDIO", "SWCLK", "GND"])],
         "nets": [{"name": n, "ports": p} for n, p in {"VUSB": ["usb.out", "reg.in"], "+3V3": ["reg.out", "mcu.vdd", "sense.vdd", "swd.VREF"], "SDA": ["mcu.PB7/PB8", "sense.sda"],
                  "SCL": ["mcu.PB3/PB4/PB5/PB6", "sense.scl"], "LAMP": ["mcu.PA4", "lamp.a"], "SWDIO": ["mcu.PA13", "swd.SWDIO"], "SWCLK": ["mcu.PA14/PA15", "swd.SWCLK"]}.items()]}
    return d | change


def nets(d, **change):
    return d | {"nets": [{"name": n["name"], "ports": change.get(n["name"].replace("+", ""), n["ports"])} for n in d["nets"]]}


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
