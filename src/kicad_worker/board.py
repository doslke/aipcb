"""Runs under KiCad's bundled Python: board.py <action> <job.json> <result.json>"""
import json
import sys

import pcbnew
from pcbnew import FromMM, ToMM, VECTOR2I

ORIGIN = (50.0, 50.0)  # board top-left on the sheet, mm


def pt(x, y):
    return VECTOR2I(FromMM(ORIGIN[0] + x), FromMM(ORIGIN[1] + y))


def save(board, path):
    if not pcbnew.SaveBoard(path, board, True):  # True: leave .kicad_pro alone
        raise RuntimeError("SaveBoard failed")


def build(job):
    board = pcbnew.CreateEmptyBoard()
    board.SetCopperLayerCount(2)
    nets, pin_net = {}, {}
    for name, nodes in job["nets"].items():
        nets[name] = pcbnew.NETINFO_ITEM(board, name)
        board.Add(nets[name])
        for ref, num in nodes:
            pin_net[(ref, num)] = name
    used = set()
    for c in job["components"]:
        lib, name = c["footprint"].split(":")
        fp = pcbnew.FootprintLoad(f"{job['footprint_dir']}/{lib}.pretty", name)
        if fp is None:
            raise RuntimeError(f"footprint not found: {c['footprint']}")
        fp.SetFPIDAsString(c["footprint"])
        fp.SetReference(c["ref"])
        fp.SetValue(c["value"])
        fp.SetPath(pcbnew.KIID_PATH("/" + c["uuid"]))
        fp.SetSheetname("/")
        fp.SetSheetfile(job["name"] + ".kicad_sch")
        for k, v in c["fields"].items():
            fp.SetField(k, v)
            fp.GetField(k).SetVisible(False)
        board.Add(fp)
        fp.SetPosition(pt(c["x"], c["y"]))
        fp.SetOrientationDegrees(c["rot"])
        for pad in fp.Pads():
            key = (c["ref"], pad.GetNumber())
            if key in pin_net:
                pad.SetNet(nets[pin_net[key]])
                used.add(key)
            # Fine-pitch pads have no room for thermal spokes; joined solidly they still reflow well.
            size = pad.GetSize()
            if len(fp.Pads()) > 2 and pad.GetAttribute() == pcbnew.PAD_ATTRIB_SMD and min(size.x, size.y) <= FromMM(0.65):
                pad.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
    missing = sorted(set(pin_net) - used)
    if missing:
        raise RuntimeError(f"schematic pins with no pad in the footprint: {missing}")
    w, h = job["width"], job["height"]
    edge = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_RECT)
    edge.SetStart(pt(0, 0))
    edge.SetEnd(pt(w, h))
    edge.SetLayer(pcbnew.Edge_Cuts)
    edge.SetWidth(FromMM(0.1))
    board.Add(edge)
    for t in job.get("locked_tracks", []):
        for a, b in zip(t["points"], t["points"][1:]):
            seg = pcbnew.PCB_TRACK(board)
            seg.SetStart(pt(*a))
            seg.SetEnd(pt(*b))
            seg.SetWidth(FromMM(t["width"]))
            seg.SetLayer(board.GetLayerID(t["layer"]))
            seg.SetNet(nets[t["net"]])
            seg.SetLocked(True)
            board.Add(seg)
    hidden, trimmed = silkscreen(board, job)
    save(board, job["pcb"])
    return {"footprints": len(board.GetFootprints()), "hidden_references": hidden, "trimmed": trimmed}


def _rect(box, grow=0.0):
    g = FromMM(grow)
    return (box.GetLeft() - g, box.GetTop() - g, box.GetRight() + g, box.GetBottom() + g)


def _hits(a, others):
    return any(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3] for b in others)


def silkscreen(board, job):
    """Trim artwork at the board edge and find a clear place for every reference.

    Text is 1.0 mm high with 0.15 mm lines, the smallest the fab prints reliably. A
    reference with no clear spot moves to the assembly drawing.
    """
    w, h = job["width"], job["height"]
    lo, hi = pt(0.2, 0.2), pt(w - 0.2, h - 0.2)
    inside = (lo.x, lo.y, hi.x, hi.y)
    ink, pads, trimmed = [], [], []
    for fp in board.GetFootprints():
        for item in list(fp.GraphicalItems()):
            if item.GetLayer() != pcbnew.F_SilkS:
                continue
            r = _rect(item.GetBoundingBox())
            if r[0] < inside[0] or r[1] < inside[1] or r[2] > inside[2] or r[3] > inside[3]:
                fp.Delete(item)
                if fp.GetReference() not in trimmed:
                    trimmed.append(fp.GetReference())
            else:
                ink.append(_rect(item.GetBoundingBox(), 0.1))
        pads += [_rect(p.GetBoundingBox(), 0.15) for p in fp.Pads()]
    hidden = []
    done = []
    for fp in sorted(board.GetFootprints(), key=lambda f: (-f.GetPadCount(), f.GetReference())):
        t = fp.Reference()
        t.SetLayer(pcbnew.F_SilkS)
        t.SetTextSize(VECTOR2I(FromMM(1.0), FromMM(1.0)))
        t.SetTextThickness(FromMM(0.15))
        t.SetHorizJustify(pcbnew.GR_TEXT_H_ALIGN_CENTER)
        t.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_CENTER)
        t.SetKeepUpright(True)
        body = [_rect(p.GetBoundingBox()) for p in fp.Pads()]
        x0, y0 = min(b[0] for b in body), min(b[1] for b in body)
        x1, y1 = max(b[2] for b in body), max(b[3] for b in body)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        spots = []
        for gap in (0.75, 1.0, 1.3):
            g = FromMM(gap)
            for angle in (0, 90):
                t.SetTextAngleDegrees(angle)
                t.SetPosition(VECTOR2I(cx, cy))
                bb = t.GetBoundingBox()
                tw, th = bb.GetWidth() // 2, bb.GetHeight() // 2
                for k in (0, -1, 1, -2, 2, -3, 3):
                    sx, sy = k * (x1 - x0) // 6, k * (y1 - y0) // 6
                    spots += [(gap, angle, cx + sx, y0 - g + FromMM(0.4) - th), (gap, angle, cx + sx, y1 + g - FromMM(0.4) + th),
                              (gap, angle, x0 - g + FromMM(0.4) - tw, cy + sy), (gap, angle, x1 + g - FromMM(0.4) + tw, cy + sy)]
        for _, angle, x, y in spots:
            t.SetTextAngleDegrees(angle)
            t.SetPosition(VECTOR2I(int(x), int(y)))
            r = _rect(t.GetBoundingBox())
            if r[0] >= inside[0] and r[1] >= inside[1] and r[2] <= inside[2] and r[3] <= inside[3] and not _hits(r, pads) and not _hits(r, ink) and not _hits(r, done):
                done.append(_rect(t.GetBoundingBox(), 0.1))
                break
        else:
            t.SetTextAngleDegrees(0)
            t.SetPosition(VECTOR2I(cx, cy))
            t.SetLayer(pcbnew.F_Fab)
            hidden.append(fp.GetReference())
    return hidden, trimmed


def pour(board, job):
    """Ground on both sides. Added after routing: the router would take the pour as already connected."""
    w, h, m = job["width"], job["height"], 0.5
    for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
        z = pcbnew.ZONE(board)
        z.SetLayer(layer)
        z.SetNet(board.FindNet(job["pour_net"]))
        o = z.Outline()
        o.NewOutline()
        for x, y in ((m, m), (w - m, m), (w - m, h - m), (m, h - m)):
            p = pt(x, y)
            o.Append(p.x, p.y)
        z.SetLocalClearance(FromMM(0.2))
        z.SetMinThickness(FromMM(0.2))
        z.SetThermalReliefGap(FromMM(0.25))
        z.SetThermalReliefSpokeWidth(FromMM(0.3))
        # With keep_islands, pieces cut off by tracks stay for now so that stitching vias can reach them.
        z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_NEVER if job.get("keep_islands") else pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
        z.SetAssignedPriority(0)
        board.Add(z)


def export_dsn(job):
    board = pcbnew.LoadBoard(job["pcb"])
    if not pcbnew.ExportSpecctraDSN(board, job["dsn"]):
        raise RuntimeError("ExportSpecctraDSN failed")
    return {}


def import_ses(job):
    board = pcbnew.LoadBoard(job["pcb"])
    if not pcbnew.ImportSpecctraSES(board, job["ses"]):
        raise RuntimeError("ImportSpecctraSES failed")
    # The router squeezes a few short pieces below what we allow; restore them and let DRC decide.
    least = FromMM(job.get("min_width", 0.15))
    for t in board.GetTracks():
        if t.GetClass() != "PCB_VIA" and t.GetWidth() < least:
            t.SetWidth(least)
    # Track ends that stop just short of a via's centre are moved onto it.
    vias = [(t.GetNetCode(), t.GetPosition(), t.GetWidth(pcbnew.F_Cu) // 2) for t in board.GetTracks() if t.GetClass() == "PCB_VIA"]
    for t in board.GetTracks():
        if t.GetClass() == "PCB_VIA" or t.IsLocked():
            continue
        for get, put, far in ((t.GetStart, t.SetStart, t.GetEnd), (t.GetEnd, t.SetEnd, t.GetStart)):
            p = get()
            for net, c, r in vias:
                d = (p - c).EuclideanNorm()
                other = far()
                if net == t.GetNetCode() and 0 < d <= FromMM(0.05) and other != c:
                    put(c)
                    break
    if job.get("pour_net"):
        pour(board, job)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.BuildConnectivity()
    save(board, job["pcb"])
    return facts(job)


def facts(job):
    board = pcbnew.LoadBoard(job["pcb"])
    board.BuildConnectivity()
    per_net, vias, locked = {}, 0, 0
    for t in board.GetTracks():
        locked += t.IsLocked()
        n = per_net.setdefault(t.GetNetname(), {"length": 0.0, "vias": 0, "min_width": None, "layers": []})
        if t.GetClass() == "PCB_VIA":
            n["vias"] += 1
            vias += 1
            continue
        n["length"] = round(n["length"] + ToMM(t.GetLength()), 3)
        w = round(ToMM(t.GetWidth()), 3)
        n["min_width"] = w if n["min_width"] is None else min(w, n["min_width"])
        if t.GetLayerName() not in n["layers"]:
            n["layers"].append(t.GetLayerName())
    return {"unrouted": board.GetConnectivity().GetUnconnectedCount(False), "vias": vias, "locked": locked, "nets": per_net,
            "footprints": len(board.GetFootprints())}


def _poly(chain):
    return [[round(ToMM(chain.CPoint(i).x) - ORIGIN[0], 4), round(ToMM(chain.CPoint(i).y) - ORIGIN[1], 4)] for i in range(chain.PointCount())]


def dump(job):
    """The whole board as plain geometry, in millimetres from its top-left corner."""
    board = pcbnew.LoadBoard(job["pcb"])
    layers = {"F.Cu": pcbnew.F_Cu, "B.Cu": pcbnew.B_Cu}
    out = {"pads": [], "tracks": [], "vias": [], "fills": {"F.Cu": [], "B.Cu": []}, "keepouts": [], "parts": {}}
    xy = lambda p: (round(ToMM(p.x) - ORIGIN[0], 4), round(ToMM(p.y) - ORIGIN[1], 4))
    zones = list(board.Zones())
    for fp in board.GetFootprints():
        zones += list(fp.Zones())
        px, py = xy(fp.GetPosition())
        out["parts"][fp.GetReference()] = {"x": px, "y": py, "rot": round(fp.GetOrientationDegrees()) % 360}
        for pad in fp.Pads():
            on = [n for n, l in layers.items() if pad.IsOnLayer(l)]
            if not on:
                continue
            shape = pad.GetEffectivePolygon(layers[on[0]], pcbnew.ERROR_OUTSIDE)
            x, y = xy(pad.GetPosition())
            out["pads"].append({"ref": fp.GetReference(), "num": pad.GetNumber(), "net": pad.GetNetname(), "layers": on, "x": x, "y": y,
                                "poly": _poly(shape.Outline(0)), "hole": round(ToMM(pad.GetDrillSize().x), 3), "spokes": round(pad.GetThermalSpokeAngle().AsDegrees()) % 90})
    for t in board.GetTracks():
        if t.GetClass() == "PCB_VIA":
            x, y = xy(t.GetPosition())
            out["vias"].append({"net": t.GetNetname(), "x": x, "y": y, "d": round(ToMM(t.GetWidth(pcbnew.F_Cu)), 3), "hole": round(ToMM(t.GetDrill()), 3)})
        else:
            (a, b), (c, d) = xy(t.GetStart()), xy(t.GetEnd())
            out["tracks"].append({"net": t.GetNetname(), "layer": t.GetLayerName(), "a": [a, b], "b": [c, d], "w": round(ToMM(t.GetWidth()), 3), "locked": t.IsLocked()})
    for z in zones:
        if z.GetIsRuleArea():
            if z.GetDoNotAllowTracks():
                out["keepouts"].append({"layers": [n for n, l in layers.items() if z.IsOnLayer(l)], "poly": _poly(z.Outline().Outline(0))})
            continue
        for n, l in layers.items():
            if z.IsOnLayer(l):
                ps = z.GetFilledPolysList(l)
                for i in range(ps.OutlineCount()):
                    out["fills"][n].append({"net": z.GetNetname(), "outer": _poly(ps.Outline(i)), "holes": [_poly(ps.Hole(i, h)) for h in range(ps.HoleCount(i))]})
    return out


def edit(job):
    """Apply a list of small changes, then refill the pour."""
    board = pcbnew.LoadBoard(job["pcb"])
    res = {}
    for op in job["ops"]:
        if op["op"] == "silkscreen":  # find places for the references again after parts moved
            res["hidden_references"], _ = silkscreen(board, op)
            continue
        if op["op"] == "clear_net":
            for t in list(board.GetTracks()):
                if t.GetNetname() == op["net"] and (not t.IsLocked() or op.get("locked")):
                    board.Delete(t)
            continue
        if op["op"] == "delete_track":
            ends = {(pt(*op["a"]).x, pt(*op["a"]).y), (pt(*op["b"]).x, pt(*op["b"]).y)}
            near = lambda p: any(abs(p.x - x) < 200 and abs(p.y - y) < 200 for x, y in ends)
            for t in list(board.GetTracks()):
                if t.GetClass() != "PCB_VIA" and t.GetNetname() == op["net"] and op.get("layer", t.GetLayerName()) == t.GetLayerName() and near(t.GetStart()) and near(t.GetEnd()):
                    board.Delete(t)
            continue
        if op["op"] == "delete_via":
            at = pt(op["x"], op["y"])
            for t in list(board.GetTracks()):
                if t.GetClass() == "PCB_VIA" and t.GetNetname() == op["net"] and abs(t.GetPosition().x - at.x) < 200 and abs(t.GetPosition().y - at.y) < 200:
                    board.Delete(t)
            continue
        if op["op"] == "move":
            fp = board.FindFootprintByReference(op["ref"])
            fp.SetPosition(pt(op["x"], op["y"]))
            fp.SetOrientationDegrees(op["rot"])
            continue
        if op["op"] == "spokes":  # turn the thermal spokes of a pad by 45 degrees
            for pad in board.FindFootprintByReference(op["ref"]).Pads():
                if pad.GetNumber() == op["num"]:
                    pad.SetThermalSpokeAngle(pcbnew.EDA_ANGLE(op["angle"], pcbnew.DEGREES_T))
            continue
        net = board.FindNet(op["net"])
        if op["op"] == "track":
            t = pcbnew.PCB_TRACK(board)
            t.SetStart(pt(*op["a"]))
            t.SetEnd(pt(*op["b"]))
            t.SetWidth(FromMM(op["w"]))
            t.SetLayer(board.GetLayerID(op["layer"]))
        elif op["op"] == "via":
            t = pcbnew.PCB_VIA(board)
            t.SetPosition(pt(op["x"], op["y"]))
            t.SetWidth(FromMM(op["d"]))
            t.SetDrill(FromMM(op["hole"]))
        else:
            raise RuntimeError(f"unknown operation {op['op']}")
        t.SetNet(net)
        t.SetLocked(bool(op.get("locked")))
        board.Add(t)
    if board.Zones():
        for z in board.Zones():
            if not z.GetIsRuleArea():
                z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
        pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.BuildConnectivity()
    save(board, job["pcb"])
    return res


if __name__ == "__main__":
    action, job_file, res_file = sys.argv[1:4]
    with open(job_file, encoding="utf-8") as f:
        job = json.load(f)
    res = {"build": build, "export_dsn": export_dsn, "import_ses": import_ses, "facts": facts, "dump": dump, "edit": edit}[action](job)
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
