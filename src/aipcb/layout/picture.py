"""Pictures of a board for a person or a model: one per copper layer, with a millimetre grid."""
from __future__ import annotations

import pymupdf

from .router import LAYERS

COLOR = {"F.Cu": (0.80, 0.15, 0.15), "B.Cu": (0.15, 0.30, 0.80)}


def draw(dump: dict, width: float, height: float, layer: str, scale: float = 18.0, mark: set[str] = frozenset()) -> bytes:
    """PNG of one layer. Ground copper is pale, nets in mark are drawn green."""
    m = 3.0
    page = pymupdf.open().new_page(width=(width + 2 * m) * scale, height=(height + 2 * m) * scale)
    p = lambda x, y: pymupdf.Point((x + m) * scale, (y + m) * scale)
    sh = page.new_shape()

    def poly(points, fill, stroke=None):
        sh.draw_polyline([p(*q) for q in points] + [p(*points[0])])
        sh.finish(color=stroke, fill=fill, width=0.4, even_odd=True)

    sh.draw_rect(pymupdf.Rect(p(0, 0), p(width, height)))
    sh.finish(color=(0, 0, 0), fill=(1, 1, 1), width=2)
    pale = tuple(1 - (1 - c) * 0.18 for c in COLOR[layer])
    for f in dump["fills"][layer]:
        poly(f["outer"], pale)
        for h in f["holes"]:
            if len(h) > 2:
                poly(h, (1, 1, 1))
    for k in range(0, int(max(width, height)) + 1, 5):
        if k <= width:
            sh.draw_line(p(k, 0), p(k, height))
        if k <= height:
            sh.draw_line(p(0, k), p(width, k))
    sh.finish(color=(0.8, 0.8, 0.8), width=0.5)
    for t in dump["tracks"]:
        if t["layer"] == layer:
            sh.draw_line(p(*t["a"]), p(*t["b"]))
            sh.finish(color=(0, 0.6, 0) if t["net"] in mark else COLOR[layer], width=max(1.0, t["w"] * scale), lineCap=1)
    for q in dump["pads"]:
        if layer in q["layers"]:
            poly(q["poly"], (0.55, 0.55, 0.55) if q["net"] == "GND" else (0.95, 0.75, 0.2), (0.3, 0.3, 0.3))
    for v in dump["vias"]:
        sh.draw_circle(p(v["x"], v["y"]), v["d"] / 2 * scale)
        sh.finish(color=(0.2, 0.2, 0.2), fill=(0.75, 0.75, 0.75) if v["net"] == "GND" else (0.3, 0.8, 0.3), width=0.5)
    sh.commit()
    seen = {}
    for q in dump["pads"]:
        seen.setdefault(q["ref"], []).append(q)
    for ref, qs in seen.items():
        page.insert_text(p(sum(q["x"] for q in qs) / len(qs) - 0.5, sum(q["y"] for q in qs) / len(qs) + 0.4), ref, fontsize=11, color=(0, 0, 0))
    for k in range(0, int(max(width, height)) + 1, 5):
        if k <= width:
            page.insert_text(p(k - 0.4, -0.6), str(k), fontsize=11)
        if k <= height:
            page.insert_text(p(-2.2, k + 0.3), str(k), fontsize=11)
    return page.get_pixmap().tobytes("png")
