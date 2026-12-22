"""Datasheets: download once, cut to the pages that matter, and check quotations against them."""
from __future__ import annotations

import re
import urllib.request
from functools import lru_cache
from pathlib import Path

import pymupdf

from ..select.catalog import DATA, Part

FOLDER = DATA / "datasheets"
WORTH = re.compile(r"absolute maximum|recommended operating|typical application|application circuit|application information|layout|decoupl|bypass|pin (function|description|configuration)|"
                   r"power.?up|start.?up|soft.?start|绝对最大|应用|布局|引脚|管脚|旁路|典型", re.I)


def fetch(part: Part) -> Path | None:
    """The part's datasheet as a local file, or None. Only the link listed with the part is used."""
    f = FOLDER / f"{part.code}.pdf"
    if f.exists():
        return f
    if not part.datasheet.startswith("https://"):
        return None
    try:
        req = urllib.request.Request(part.datasheet, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read(40_000_000)
    except OSError:
        return None
    if not data.startswith(b"%PDF"):
        return None
    FOLDER.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return f


@lru_cache(maxsize=64)
def pages(file: Path) -> tuple[str, ...]:
    try:
        with pymupdf.open(file) as d:
            return tuple(re.sub(r"[ \t]+", " ", p.get_text()).strip() for p in d)
    except (pymupdf.FileDataError, RuntimeError):
        return ()


def excerpt(file: Path, cited: str = "", limit: int = 9000) -> str:
    """Text of the most useful pages, each labelled with its number. Cited pages come first."""
    text = pages(file)
    want = {int(n) for n in re.findall(r"\bp(\d+)", cited)} | {n for a, b in re.findall(r"\bp(\d+)-(\d+)", cited) for n in range(int(a), min(int(b), int(a) + 6) + 1)}
    score = {i + 1: len(WORTH.findall(t)) * (0 if t.count(". . .") > 3 else 1) for i, t in enumerate(text)}
    order = [n for n in sorted(want) if 0 < n <= len(text)] + [n for n in sorted(score, key=lambda n: -score[n]) if score[n] and n not in want]
    out, used = [], 0
    for n in order:
        body = text[n - 1][:3000]
        if used + len(body) > limit:
            break
        out.append((n, body))
        used += len(body)
    return "\n".join(f"[page {n}]\n{b}" for n, b in sorted(out))


def _squash(s: str) -> str:
    return re.sub(r"[\s\u200b]+", "", s).lower().replace("µ", "u").replace("μ", "u").replace("–", "-").replace("−", "-")


def quoted_on(file: Path, page: int, quote: str) -> bool:
    """Whether those words really stand on that page (or the one before or after, page labels differ)."""
    text = pages(file)
    parts = [q for p in re.split(r"…|\.{3,}", quote) if (q := _squash(p))]  # words left out in the middle are fine
    if not parts or max(map(len, parts)) < 8:
        return False
    return any(0 < n <= len(text) and all(q in _squash(text[n - 1]) for q in parts) for n in (page, page - 1, page + 1))
