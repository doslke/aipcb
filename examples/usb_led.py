"""M0 board: USB-C 5 V -> 3.3 V LDO -> LED. Hand-written, no AI involved."""
from aipcb.board import BoardSpec, Place, Track
from aipcb.circuit import Circuit, Component as C, Net

R0603 = "Resistor_SMD:R_0603_1608Metric"
C0805 = "Capacitor_SMD:C_0805_2012Metric"

circuit = Circuit(
    name="usb_led",
    components=[
        C(ref="J1", symbol="Connector:USB_C_Receptacle_PowerOnly_6P", value="USB-C 5V",
          footprint="Connector_USB:USB_C_Receptacle_GCT_USB4125-xx-x_6P_TopMnt_Horizontal"),
        C(ref="R1", symbol="Device:R", value="5.1k", footprint=R0603),
        C(ref="R2", symbol="Device:R", value="5.1k", footprint=R0603),
        C(ref="C1", symbol="Device:C", value="10uF 25V", footprint=C0805),
        C(ref="U1", symbol="Regulator_Linear:AMS1117-3.3", value="AMS1117-3.3",
          footprint="Package_TO_SOT_SMD:SOT-223-3_TabPin2"),
        # AMS1117 needs some series resistance at its output, so tantalum rather than ceramic.
        C(ref="C2", symbol="Device:C_Polarized", value="22uF 10V",
          footprint="Capacitor_Tantalum_SMD:CP_EIA-3528-21_Kemet-B"),
        C(ref="R3", symbol="Device:R", value="1k", footprint=R0603),
        C(ref="D1", symbol="Device:LED", value="GREEN", footprint="LED_SMD:LED_0603_1608Metric"),
    ],
    nets=[
        Net(name="VBUS", pins=["J1.VBUS", "C1.1", "U1.VI"], cls="Power", external_power=True),
        Net(name="GND", pins=["J1.GND", "J1.SHIELD", "R1.2", "R2.2", "C1.2", "U1.GND", "C2.2", "D1.K"],
            cls="Power", external_power=True),
        Net(name="+3V3", pins=["U1.VO", "C2.1", "R3.1"], cls="Power"),
        Net(name="CC1", pins=["J1.CC1", "R1.1"]),
        Net(name="CC2", pins=["J1.CC2", "R2.1"]),
        Net(name="LED_A", pins=["R3.2", "D1.A"]),
    ],
)

# x, y in mm from the board's top-left corner; rotation counter-clockwise.
board = BoardSpec(width=40, height=25, places={
    "J1": Place(x=3.4, y=12.5, rot=270),
    "R1": Place(x=10.5, y=10.9, rot=0),
    "R2": Place(x=10.5, y=14.1, rot=0),
    "C1": Place(x=16, y=12.5, rot=90),
    "U1": Place(x=23, y=12.5, rot=0),
    "C2": Place(x=31.5, y=12.5, rot=90),
    "R3": Place(x=36, y=9, rot=90),
    "D1": Place(x=36, y=15, rot=90),
}, locked_tracks=[
    # Join the two VBUS pads behind the connector so the router does not fence in a GND pad.
    Track(net="VBUS", width=0.5, points=[(6.48, 10.98), (5.2, 10.98), (5.2, 14.02), (6.48, 14.02)]),
])
