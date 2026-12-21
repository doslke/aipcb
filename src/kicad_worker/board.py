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
    if job.get("pour_net"):
        for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
            z = pcbnew.ZONE(board)
            z.SetLayer(layer)
            z.SetNet(nets[job["pour_net"]])
            m = 0.5
            o = z.Outline()
            o.NewOutline()
            for x, y in ((m, m), (w - m, m), (w - m, h - m), (m, h - m)):
                p = pt(x, y)
                o.Append(p.x, p.y)
            z.SetLocalClearance(FromMM(0.2))
            z.SetMinThickness(FromMM(0.2))
            z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
            z.SetAssignedPriority(0)
            board.Add(z)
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
    save(board, job["pcb"])
    return {"footprints": len(board.GetFootprints())}


def export_dsn(job):
    board = pcbnew.LoadBoard(job["pcb"])
    if not pcbnew.ExportSpecctraDSN(board, job["dsn"]):
        raise RuntimeError("ExportSpecctraDSN failed")
    return {}


def import_ses(job):
    board = pcbnew.LoadBoard(job["pcb"])
    if not pcbnew.ImportSpecctraSES(board, job["ses"]):
        raise RuntimeError("ImportSpecctraSES failed")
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


if __name__ == "__main__":
    action, job_file, res_file = sys.argv[1:4]
    with open(job_file, encoding="utf-8") as f:
        job = json.load(f)
    res = {"build": build, "export_dsn": export_dsn, "import_ses": import_ses, "facts": facts}[action](job)
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
