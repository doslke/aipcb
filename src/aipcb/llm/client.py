"""One door to every language model: typed answers, a spending limit, and a record of each call.

Any service with an OpenAI-compatible chat endpoint works. The default is Alibaba Cloud
Model Studio, which serves both Qwen and DeepSeek with strict JSON schemas.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

DEFAULT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
KEY, URL = "DASHSCOPE_API_KEY", "AIPCB_LLM_URL"

# CNY per million tokens (input, output), Beijing region, busy-hour price where there are two.
# help.aliyun.com/zh/model-studio/model-pricing, read 2026-12-21.
PRICES = {"qwen4-max": (10, 30), "deepseek-v4-pro": (12, 24), "deepseek-v4.1-flash": (2, 8)}
VISION = {"qwen4-max", "deepseek-v4.1-flash"}


class LLMError(RuntimeError):
    pass


class OverBudget(LLMError):
    pass


def setting(name: str) -> str | None:
    """Environment variable, or the value saved for this Windows user since the program started."""
    if v := os.environ.get(name):
        return v
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0] or None
    except (ImportError, OSError):
        return None


@dataclass
class Config:
    main: str = "qwen4-max"  # requirements, routing changes, second opinions
    review: str = "deepseek-v4-pro"  # looks for faults; a different maker on purpose
    limit_cny: float = 5.0
    mode: str = "auto"  # auto: reuse a recorded answer to the same question; live: always ask; replay: never ask
    cache: Path = Path("data/llm")
    log: Path | None = None
    timeout: float = 300

    def model(self, role: str) -> str:
        return {"main": self.main, "review": self.review}[role]


@dataclass
class Call:
    task: str
    model: str
    tokens_in: int
    tokens_out: int
    cny: float
    seconds: float
    reused: bool


T = TypeVar("T", bound=BaseModel)


def strict_schema(model: type[BaseModel]) -> dict:
    """Pydantic's schema in the form strict mode wants: every field listed, nothing extra."""
    s = model.model_json_schema()

    def fix(n):
        if isinstance(n, dict):
            if n.get("type") == "object":
                n["additionalProperties"] = False
                n["required"] = list(n.get("properties", {}))
            n.pop("default", None)
            for v in n.values():
                fix(v)
        elif isinstance(n, list):
            for v in n:
                fix(v)
    fix(s)
    return s


@dataclass
class Client:
    cfg: Config
    calls: list[Call] = field(default_factory=list)
    held: float = 0.0  # set aside for calls that are still running
    turn: threading.Condition = field(default_factory=threading.Condition, repr=False)

    @property
    def spent(self) -> float:
        return sum(c.cny for c in self.calls if not c.reused)

    def price(self, model: str, tin: int, tout: int) -> float:
        a, b = PRICES.get(model, (20, 60))  # unknown model: assume it is expensive
        return (tin * a + tout * b) / 1e6

    def ask(self, task: str, role: str, system: str, user: str, answer: type[T], images: list[bytes] = (), think: int | None = None) -> T:
        """Send one question and return a checked answer of the requested type. think: most tokens to spend on reasoning."""
        model = self.cfg.model(role)
        if images and model not in VISION:
            raise LLMError(f"{model} cannot look at images")
        content = user if not images else [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}} for i in images]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        for attempt in (1, 2):
            text = self._send(task, model, messages, answer, think)
            try:
                return answer.model_validate_json(text)
            except ValidationError as e:
                if attempt == 2:
                    raise LLMError(f"{task}: {model} did not follow the answer format: {str(e)[:400]}") from None
                messages = messages + [{"role": "assistant", "content": text[:20000]},
                                       {"role": "user", "content": f"That answer does not fit the format. Correct it and send the whole answer again.\n{str(e)[:1500]}"}]

    def _send(self, task: str, model: str, messages: list, answer: type[BaseModel], think: int | None = None) -> str:
        schema = strict_schema(answer)
        key = hashlib.sha256(json.dumps([model, messages, schema] + ([think] if think else []), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        file = self.cfg.cache / f"{key[:32]}.json"
        if self.cfg.mode != "live" and file.exists():
            d = json.loads(file.read_text(encoding="utf-8"))
            self._note(Call(task, model, d["tokens_in"], d["tokens_out"], d["cny"], 0.0, True), messages, d["text"])
            return d["text"]
        if self.cfg.mode == "replay":
            raise LLMError(f"{task}: no recorded answer for this question, and asking is switched off")
        size = sum(len(m["content"]) if isinstance(m["content"], str) else sum(len(p.get("text", "")) or 4000 for p in m["content"]) for m in messages)
        expect = self.price(model, int(size * 0.6), 12000)  # measured: 0.3 to 0.5 tokens per character; answers up to 16000
        with self.turn:  # several calls run side by side; each must allow for what the others may still cost
            while self.spent + self.held + expect > self.cfg.limit_cny:
                if self.held <= 1e-9:
                    raise OverBudget(f"{task}: ¥{self.spent:.2f} spent, this call could cost ¥{expect:.2f}, the limit is ¥{self.cfg.limit_cny:.2f}")
                self.turn.wait()
            self.held += expect
        t = time.perf_counter()
        try:
            text, tin, tout = self._http(model, messages, answer.__name__, schema, think)
            call = Call(task, model, tin, tout, self.price(model, tin, tout), time.perf_counter() - t, False)
            self._note(call, messages, text)
        finally:
            with self.turn:
                self.held -= expect
                self.turn.notify_all()
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"task": task, "model": model, "text": text, "tokens_in": tin, "tokens_out": tout, "cny": call.cny}, ensure_ascii=False), encoding="utf-8")
        return text

    def _http(self, model: str, messages: list, name: str, schema: dict, think: int | None = None) -> tuple[str, int, int]:
        import openai
        api_key = setting(KEY)
        if not api_key:
            raise LLMError(f"no API key: set the {KEY} environment variable")
        client = openai.OpenAI(api_key=api_key, base_url=setting(URL) or DEFAULT_URL, timeout=self.cfg.timeout, max_retries=2)
        text, usage, finish = [], None, None
        try:  # streamed, because an answer with thinking can take minutes
            for part in client.chat.completions.create(model=model, messages=messages, stream=True, stream_options={"include_usage": True},
                                                       extra_body={"enable_thinking": True, "thinking_budget": think} if think else None,
                                                       response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}):
                usage = part.usage or usage
                for c in part.choices:
                    text.append(c.delta.content or "")
                    finish = c.finish_reason or finish
        except openai.AuthenticationError:
            raise LLMError("the service refused the API key") from None
        except openai.APIStatusError as e:
            if "overdue-payment" in str(e.message) or "Arrearage" in str(e.message):
                raise LLMError("the account has no credit left or a payment is overdue; no model call is possible until that is settled") from None
            raise LLMError(f"{model}: {e.status_code} {_safe(str(e.message), api_key)}") from None
        except openai.APIConnectionError as e:
            raise LLMError(f"cannot reach the service: {_safe(str(e), api_key)}") from None
        if finish == "length":
            raise LLMError(f"{model}: the answer was cut off")
        out = "".join(text)
        guess = sum(len(str(m["content"])) for m in messages)
        return out, (usage.prompt_tokens if usage else guess), (usage.completion_tokens if usage else len(out))

    def _note(self, call: Call, messages: list, text: str) -> None:
        self.calls.append(call)
        if self.cfg.log:
            self.cfg.log.parent.mkdir(parents=True, exist_ok=True)
            shown = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else [p if p["type"] == "text" else "<image>" for p in m["content"]]} for m in messages]
            with open(self.cfg.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({**call.__dict__, "messages": shown, "answer": text}, ensure_ascii=False) + "\n")

    def summary(self) -> str:
        new = [c for c in self.calls if not c.reused]
        return f"{len(new)} model calls, {sum(c.tokens_in for c in new)} tokens in, {sum(c.tokens_out for c in new)} out, about ¥{self.spent:.2f}" + (
            f"; {len(self.calls) - len(new)} recorded answers reused" if len(new) < len(self.calls) else "")


def _safe(text: str, key: str) -> str:
    return re.sub(r"sk-[\w-]{6,}", "sk-***", text.replace(key, "***"))[:500]
