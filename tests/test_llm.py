"""The model client against a local server: format, money, records, secrets."""
import json
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
from fake_llm import FakeLLM

from aipcb.llm import client as C


class Answer(BaseModel):
    name: str
    size: int | None = None


@pytest.fixture
def serve(monkeypatch, tmp_path):
    made = []

    def start(answers, **cfg):
        f = FakeLLM(answers)
        made.append(f)
        monkeypatch.setenv(C.KEY, "sk-secret-123456")
        monkeypatch.setenv(C.URL, f.url)
        return f, C.Client(C.Config(cache=tmp_path / "cache", log=tmp_path / "log.jsonl", **cfg))
    yield start
    for f in made:
        f.close()


def test_typed_answer_and_strict_request(serve):
    f, c = serve(lambda r: {"name": "电阻", "size": 3})
    assert c.ask("t", "main", "sys", "hello", Answer) == Answer(name="电阻", size=3)
    r = f.requests[0]
    assert r["model"] == "qwen4-max" and "max_tokens" not in r
    js = r["response_format"]["json_schema"]
    assert js["strict"] and js["schema"]["additionalProperties"] is False and set(js["schema"]["required"]) == {"name", "size"}
    assert c.spent == pytest.approx((1000 * 10 + 500 * 30) / 1e6)


def test_same_question_is_not_paid_for_twice(serve):
    f, c = serve(lambda r: {"name": "a", "size": 1})
    c.ask("t", "main", "s", "q", Answer)
    c.ask("t", "main", "s", "q", Answer)
    assert len(f.requests) == 1 and c.calls[1].reused and c.spent == pytest.approx(c.calls[0].cny)
    c.ask("t", "review", "s", "q", Answer)  # another model is another question
    assert len(f.requests) == 2 and f.requests[1]["model"] == "deepseek-v4-pro"
    c.cfg.mode = "replay"
    with pytest.raises(C.LLMError, match="no recorded answer"):
        c.ask("t", "main", "s", "new", Answer)


def test_wrong_format_is_returned_once_for_correction(serve):
    seen = []

    def answers(r):
        seen.append(r)
        return {"nom": 1} if len(seen) == 1 else {"name": "ok", "size": None}
    _, c = serve(answers)
    assert c.ask("t", "main", "s", "q", Answer).name == "ok"
    assert "does not fit" in seen[1]["messages"][-1]["content"]
    _, c = serve(lambda r: "not json")
    with pytest.raises(C.LLMError, match="did not follow"):
        c.ask("t", "main", "s", "other", Answer)


def test_spending_limit_stops_before_the_call(serve):
    f, c = serve(lambda r: {"name": "a", "size": 1}, limit_cny=0.5)
    c.ask("t", "main", "s", "q", Answer)
    with pytest.raises(C.OverBudget):
        c.ask("t", "main", "s", "x" * 60000, Answer)
    assert len(f.requests) == 1


def test_errors_are_clear_and_never_show_the_key(serve):
    _, c = serve(lambda r: (400, "bad request for sk-secret-123456"))
    with pytest.raises(C.LLMError) as e:
        c.ask("t", "main", "s", "q", Answer)
    assert "400" in str(e.value) and "secret" not in str(e.value)
    _, c = serve(lambda r: (401, "no"))
    with pytest.raises(C.LLMError, match="refused the API key"):
        c.ask("t", "main", "s", "q", Answer)


def test_missing_key(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "setting", lambda n: None)
    with pytest.raises(C.LLMError, match=C.KEY):
        C.Client(C.Config(cache=tmp_path)).ask("t", "main", "s", "q", Answer)


def test_records_hold_no_key_or_image(serve, tmp_path):
    f, c = serve(lambda r: {"name": "a", "size": 1})
    c.ask("t", "main", "s", "q", Answer, images=[b"\x89PNG-data"])
    assert f.requests[0]["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    everything = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.json*"))
    assert "secret" not in everything and "base64" not in everything
    with pytest.raises(C.LLMError, match="cannot look"):
        c.ask("t", "review", "s", "q", Answer, images=[b"x"])


def test_thinking_can_be_limited(serve):
    f, c = serve(lambda r: {"name": "a", "size": 1})
    c.ask("t", "main", "s", "q", Answer)
    c.ask("t", "main", "s", "q", Answer, think=4000)
    assert "thinking_budget" not in f.requests[0] and f.requests[1]["thinking_budget"] == 4000 and f.requests[1]["enable_thinking"] is True


def test_parallel_calls_share_one_limit(serve):
    from concurrent.futures import ThreadPoolExecutor
    import time

    def slow(r):
        time.sleep(0.2)
        return {"name": "a", "size": 1}
    f, c = serve(slow, limit_cny=0.4)  # each call sets aside about 0.36, so they must take turns

    def go(i):
        try:
            return c.ask("t", "main", "s", f"q{i}", Answer)
        except C.OverBudget:
            return None
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(go, range(6)))
    assert c.spent <= 0.4 and abs(c.held) < 1e-9
    assert sum(g is not None for g in got) == len(f.requests) < 6
