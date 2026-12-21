"""Unselected mistakes: remove every part, and change every passive value tenfold.

Not every change is an error (a missing LED is not), so this lists what went
unnoticed for a person to judge instead of claiming a pass rate.
"""
from __future__ import annotations

from faults import board, base, remove, tweak
from aipcb.design.rules import check

VALUE = {"resistor": "resistance", "mlcc": "capacitance", "tantalum": "capacitance", "inductor": "inductance"}


def main() -> None:
    for name in ("sensor_node", "dc_logger", "usb_meter"):
        role = {r: s.id for s in base(name).assembly.request.slots for r in s.refs}
        for what in ("removed", "x10", "/10"):
            total, missed = 0, []
            for ref in list(role):
                b = board(name)
                key = VALUE.get(b.kinds[ref])
                if what == "removed":
                    remove(b, ref)
                elif key:
                    tweak(b, ref, **{key: b.val(ref, key) * (10 if what == "x10" else 0.1)})
                else:
                    continue
                total += 1
                try:
                    b.refresh()
                    if not check(b):
                        missed.append(role[ref])
                except ValueError:  # the netlist itself is refused
                    pass
            print(f"{name:12} {what:8} noticed {total - len(missed):2} of {total:2}; unnoticed: {', '.join(missed) or '-'}")


if __name__ == "__main__":
    main()
