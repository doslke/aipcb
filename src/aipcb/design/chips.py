"""Facts about specific parts, each read from the maker's datasheet.

Facts hold only for the listed maker: parts sold under the same number by other
makers have been seen with lower limits (AMS1117-3.3: 12 V instead of 15 V).
Voltages in V, currents in A, resistances in ohm, capacitances in F, degrees C.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Cap:
    """Capacitance required between a pin's net and ground."""
    pin: str  # "@out" is the output of a buck converter, beyond its inductor
    farad: float
    kind: str = "any"  # any / ceramic / tantalum


@dataclass(frozen=True)
class Chip:
    key: str
    kind: str  # ldo / buck / mcu / sensor / fet / connector / switch / header / esd
    parts: tuple[tuple[str, str], ...]  # (part number, maker as listed by JLCPCB contains this)
    symbol: str
    footprint: str
    source: str
    abs_max: dict[str, float] = field(default_factory=dict)  # pin -> volts to ground
    supply: dict[str, tuple[float, float]] = field(default_factory=dict)  # supply pin -> working range
    io_max: float | None = None  # other pins, absolute limit to ground
    io_max_rel: float | None = None  # other pins, limit above the chip's own supply
    i_max: float = 0.0  # own peak consumption
    i_avg: float | None = None  # for heating; i_max when unknown
    i_supply_min: float = 0.0  # the maker asks for a supply able to give this much
    caps: tuple[Cap, ...] = ()
    need: dict[str, str] = field(default_factory=dict)  # pin -> high / low / high_or_open / not_low / driven
    pin_cap: dict[str, tuple[float, float]] = field(default_factory=dict)  # capacitor expected at a control pin
    i2c: tuple[str, str] | None = None  # (sda, scl)
    address: dict[str, int] = field(default_factory=dict)  # level of the address pin -> address
    address_pin: str | None = None
    functions: dict[str, str] = field(default_factory=dict)  # pin -> peripheral functions; empty when any pin will do
    roles: dict[str, str] = field(default_factory=dict)  # pin -> uart_tx / uart_rx / usb_dp / usb_dn / swdio / swclk
    # regulators
    vin: str = ""
    vout_pin: str = ""
    vout: float | None = None
    vout_tol: float = 0.0
    iout: float = 0.0
    dropout: tuple[tuple[float, float], ...] = ()
    theta_ja: float | None = None
    tj_max: float = 125.0
    iq: float = 0.0
    sw: str = ""
    boot: str = ""
    fb: str = ""
    vref: float | None = None
    vref_tol: float = 0.0
    fsw: float = 0.0
    inductor: tuple[float, float] = (0.0, 0.0)
    cout_max: float = 0.0  # above this the control loop may become unstable
    ipeak_min: float = 0.0
    # fets and connectors
    vds_max: float = 0.0
    vgs_max: float = 0.0
    rds_on: float = 0.0
    i_rating: float = 0.0
    v_rating: float = 0.0
    humidity: bool = False  # sensor that also measures humidity
    hardware: bool = False  # connector or switch: a global minimum price does not apply


K, M, U, N = 1e3, 1e6, 1e-6, 1e-9
_ALL = [
    # -- linear regulators ---------------------------------------------------
    Chip("AMS1117-3.3", "ldo", (("AMS1117-3.3", "Advanced Monolithic"),), "Regulator_Linear:AMS1117-3.3",
         "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
         "AMS1117 datasheet p2 (15 V, 90 C/W), p3 (1.3 V dropout at 0.8 A, 11 mA), p4 (22 uF solid tantalum ensures stability)",
         abs_max={"VI": 15}, supply={"VI": (4.75, 12)}, caps=(Cap("VI", 10 * U), Cap("VO", 22 * U, "tantalum")),
         vin="VI", vout_pin="VO", vout=3.3, vout_tol=0.02, iout=0.8, dropout=((0.8, 1.3),), theta_ja=90, tj_max=125, iq=0.011),
    Chip("AP2112K-3.3", "ldo", (("AP2112K-3.3TRG1", "Diodes"),), "Regulator_Linear:AP2112K-3.3", "Package_TO_SOT_SMD:SOT-23-5",
         "AP2112 DS39724 rev 2-2 p2 (1 uF X5R/X7R), p3 (6.5 V, 184 C/W, 2.5-6.0 V), p4 (EN 1.5 V, 3 M pull-down), p8 (dropout, 1.5 %)",
         abs_max={"VIN": 6.5, "EN": 6.5}, supply={"VIN": (2.5, 6.0)}, caps=(Cap("VIN", 1 * U), Cap("VOUT", 1 * U)), need={"EN": "high"},
         vin="VIN", vout_pin="VOUT", vout=3.3, vout_tol=0.015, iout=0.6, dropout=((0.01, 0.008), (0.3, 0.2), (0.6, 0.4)), theta_ja=184, tj_max=150, iq=80e-6),
    Chip("ME6211C33", "ldo", (("ME6211C33M5G-N", "MICRONE"),), "Regulator_Linear:ME6211C33M5", "Package_TO_SOT_SMD:SOT-23-5",
         "ME6211 V22 p2 (1 uF in and out), p5 (6.5 V; 410 C/W is the SOT23-3 figure, SOT23-5 is not listed), p9 (0.5 A, dropout, CE 1.0 V)",
         abs_max={"V_{IN}": 6.5, "CE": 6.5}, supply={"V_{IN}": (2.0, 6.0)}, caps=(Cap("V_{IN}", 1 * U), Cap("V_{OUT}", 1 * U)), need={"CE": "high"},
         vin="V_{IN}", vout_pin="V_{OUT}", vout=3.3, vout_tol=0.01, iout=0.5, dropout=((0.1, 0.12), (0.2, 0.26)), theta_ja=410, tj_max=150, iq=60e-6),
    # -- buck converters -------------------------------------------------------
    Chip("AP63205", "buck", (("AP63205WU-7", "Diodes"),), "Regulator_Switching:AP63205WU", "Package_TO_SOT_SMD:TSOT-23-6",
         "AP63200 family DS41326 rev 3-2 p4 (35 V, 3.8-32 V, 89 C/W), p5 (2.5 A minimum limit, 1.1 MHz), p13 table 3 (4.7 uH, 10 uF, 2x22 uF, 100 nF)",
         abs_max={"IN": 35, "EN": 35, "FB": 6}, supply={"IN": (3.8, 32)}, caps=(Cap("IN", 10 * U, "ceramic"), Cap("FB", 44 * U, "ceramic")),
         need={"EN": "high_or_open"}, vin="IN", vout=5.0, vout_tol=0.02, iout=2.0, theta_ja=89, tj_max=150, sw="SW", boot="BST", fb="FB",
         fsw=1.1e6, inductor=(3.3 * U, 6.8 * U), ipeak_min=2.5),
    Chip("AP63203", "buck", (("AP63203WU-7", "Diodes"),), "Regulator_Switching:AP63203WU", "Package_TO_SOT_SMD:TSOT-23-6",
         "AP63200 family DS41326 rev 3-2 p4, p5, p13 table 2 (3.9 uH, 10 uF, 2x22 uF, 100 nF)",
         abs_max={"IN": 35, "EN": 35, "FB": 6}, supply={"IN": (3.8, 32)}, caps=(Cap("IN", 10 * U, "ceramic"), Cap("FB", 44 * U, "ceramic")),
         need={"EN": "high_or_open"}, vin="IN", vout=3.3, vout_tol=0.02, iout=2.0, theta_ja=89, tj_max=150, sw="SW", boot="BST", fb="FB",
         fsw=1.1e6, inductor=(3.3 * U, 6.8 * U), ipeak_min=2.5),
    Chip("TPS563201", "buck", (("TPS563201DDCR", "Texas"),), "Regulator_Switching:TPS563201", "Package_TO_SOT_SMD:SOT-23-6",
         "TPS563201 SLVSD90 p3 (19 V), p4 (92.6 C/W, 125 C), p5 (0.768 V +-2.5 %, EN 1.6 V, 3.3 A minimum limit), p13 table 2 (L, R, 20-68 uF), p14 (10 uF in, 0.1 uF boot)",
         abs_max={"VIN": 19, "EN": 19, "VFB": 6.5}, supply={"VIN": (4.5, 17)}, caps=(Cap("VIN", 10 * U, "ceramic"), Cap("@out", 20 * U, "ceramic")), need={"EN": "high"},
         vin="VIN", iout=3.0, theta_ja=92.6, tj_max=150, sw="SW", boot="VBST", fb="VFB", vref=0.768, vref_tol=0.025,
         fsw=580e3, inductor=(2.2 * U, 4.7 * U), cout_max=68 * U, ipeak_min=3.3),
    # -- processors --------------------------------------------------------------
    Chip("STM32G030F6", "mcu", (("STM32G030F6P6", "ST"), ("STM32G030F6P6TR", "ST")), "MCU_ST_STM32G0:STM32G030F6Px", "Package_SO:TSSOP-20_4.4x6.5mm_P0.65mm",
         "STM32G030 DS12991 rev 3 p39 (100 nF + 4.7 uF), p40 (4.0 V, inputs 4.0 V), p41 (2.0-3.6 V), p44 (8.3 mA), p65 (reset pull-up 25-55 k)",
         abs_max={"VDD": 4.0}, supply={"VDD": (2.0, 3.6)}, io_max=4.0, i_max=0.0083, caps=(Cap("VDD", 100 * N), Cap("VDD", 4.7 * U)),
         need={"NRST": "not_low"}, pin_cap={"NRST": (30 * N, 330 * N)}, roles={"PA13": "swdio", "PA14/PA15": "swclk", "PA2": "uart_tx", "PA3": "uart_rx"},
         functions={  # tables 12 to 14, p31-36
             "PB7/PB8": "I2C1_SDA I2C1_SCL USART1_RX", "PB9/PC14": "I2C1_SDA", "PA2": "USART2_TX", "PA3": "USART2_RX", "PA9/PA11": "USART1_TX I2C1_SCL I2C2_SCL",
             "PA10/PA12": "USART1_RX I2C1_SDA I2C2_SDA", "PA14/PA15": "USART2_TX USART2_RX", "PB3/PB4/PB5/PB6": "USART1_TX I2C1_SCL"}),
    Chip("STM32F103C8", "mcu", (("STM32F103C8T6", "ST"),), "MCU_ST_STM32F1:STM32F103C8Tx", "Package_QFP:LQFP-48_7x7mm_P0.5mm",
         "STM32F103 DS5319 rev 18 p36 (100 nF per VDD, 4.7 uF, VDDA 10 nF + 1 uF), p38 (2.0-3.6 V, VDDA equal to VDD), p41 (50.3 mA)",
         abs_max={"VDD": 4.0, "VDDA": 4.0, "VBAT": 4.0}, supply={"VDD": (2.0, 3.6), "VDDA": (2.0, 3.6), "VBAT": (1.8, 3.6)}, io_max=4.0, i_max=0.0503,
         caps=(Cap("VDD", 100 * N), Cap("VDD", 100 * N), Cap("VDD", 100 * N), Cap("VDD", 4.7 * U), Cap("VDDA", 10 * N), Cap("VDDA", 1 * U)),
         need={"NRST": "not_low", "BOOT0": "low"}, pin_cap={"NRST": (30 * N, 330 * N)}, roles={"PA13": "swdio", "PA14": "swclk", "PA9": "uart_tx", "PA10": "uart_rx"},
         functions={  # table 5, p28-34
             "PB6": "I2C1_SCL USART1_TX", "PB7": "I2C1_SDA USART1_RX", "PB8": "I2C1_SCL", "PB9": "I2C1_SDA", "PB10": "I2C2_SCL USART3_TX", "PB11": "I2C2_SDA USART3_RX",
             "PA2": "USART2_TX", "PA3": "USART2_RX", "PA9": "USART1_TX", "PA10": "USART1_RX"}),
    Chip("ESP32-C3-WROOM-02", "mcu", (("ESP32-C3-WROOM-02-N4", "Espressif"),), "RF_Module:ESP32-C3-WROOM-02", "RF_Module:ESP32-C3-WROOM-02",
         "ESP32-C3-WROOM-02 v1.4 p11 (EN must not float), p12-13 (IO2, IO8, IO9 at reset), p20 (3.0-3.6 V, supply 0.5 A), p21 (345 mA peak), p32 (10 uF, 0.1 uF, EN 10 k + 1 uF). "
         "Average current assumes 20 % transmit and 80 % receive",
         abs_max={"3V3": 3.6}, supply={"3V3": (3.0, 3.6)}, io_max_rel=0.3, i_max=0.345, i_avg=0.136, i_supply_min=0.5,
         caps=(Cap("3V3", 10 * U), Cap("3V3", 100 * N)), need={"EN": "high", "IO2": "high", "IO8": "high", "IO9": "not_low"}, pin_cap={"EN": (470 * N, 4.7 * U)},
         roles={"IO18": "usb_dn", "IO19": "usb_dp", "IO21/TXD": "uart_tx", "IO20/RXD": "uart_rx"}),
    # -- sensors -------------------------------------------------------------------
    Chip("SHT30", "sensor", (("SHT30-DIS-B10KS", "Sensirion"), ("SHT30-DIS-B2.5KS", "Sensirion")), "Sensor_Humidity:SHT30-DIS",
         "Sensor_Humidity:Sensirion_DFN-8-1EP_2.5x2.5mm_P0.5mm_EP1.1x1.7mm",
         "SHT3x-DIS version 6 p6 (2.15-5.5 V), p7 (6 V, pins VDD+0.3 V), p8 (100 nF, R to VSS, nRESET may float, address pin)",
         abs_max={"VDD": 6}, supply={"VDD": (2.15, 5.5)}, io_max_rel=0.3, i_max=0.0015, caps=(Cap("VDD", 100 * N),),
         need={"R": "low", "ADDR": "driven"}, i2c=("SDA", "SCL"), address={"low": 0x44, "high": 0x45}, address_pin="ADDR", humidity=True),
    Chip("SHT40", "sensor", (("SHT40-AD1B-R2", "Sensirion"), ("SHT40-AD1B-R3", "Sensirion")), "Sensor_Humidity:SHT4x",
         "Sensor_Humidity:Sensirion_DFN-4_1.5x1.5mm_P0.8mm_SHT4x_NoCentralPad",
         "SHT4x version 2 p1 (address 0x44), p7 (1.08-3.6 V, pull-up above 390 ohm), p8 (pins VDD+0.3 V)",
         abs_max={"VDD": 4.0}, supply={"VDD": (1.08, 3.6)}, io_max_rel=0.3, i_max=0.0005, caps=(Cap("VDD", 100 * N),),
         i2c=("SDA", "SCL"), address={"": 0x44}, humidity=True),
    Chip("TMP102", "sensor", (("TMP102AIDRLR", "Texas"),), "Sensor_Temperature:TMP102xxDRL", "Package_TO_SOT_SMD:SOT-563",
         "TMP102 ZHCSIX4I p3 (pins), p4 (4 V), p5 (1.4-3.6 V, 10 uA), p11 (addresses), p20 (10 nF)",
         abs_max={"V+": 4}, supply={"V+": (1.4, 3.6)}, io_max=4.0, i_max=0.00001, caps=(Cap("V+", 10 * N),), need={"ADD0": "driven"},
         i2c=("SDA", "SCL"), address={"low": 0x48, "high": 0x49}, address_pin="ADD0"),
    # -- protection, connectors, switches ----------------------------------------------
    Chip("AO3401A", "fet", (("AO3401A", "Alpha"),), "Transistor_FET:AO3401A", "Package_TO_SOT_SMD:SOT-23",
         "AO3401A rev 3.1 p1 (-30 V, +-12 V gate, 85 mohm at -2.5 V, 125 C/W)", vds_max=30, vgs_max=12, rds_on=0.085, theta_ja=125, tj_max=150, i_rating=3.2),
    Chip("USBLC6-2", "esd", (("USBLC6-2SC6", "ST"),), "Power_Protection:USBLC6-2SC6", "Package_TO_SOT_SMD:SOT-23-6",
         "USBLC6-2 rev 5 p1 (pinout), p2 (5.25 V working)", v_rating=5.5, hardware=True),
    Chip("USB-C-16P", "connector", (("TYPE-C-31-M-12", "Hroparts"),), "Connector:USB_C_Receptacle_USB2.0_16P", "Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12",
         "JLCPCB C165948 attributes (5 A, 20 V); drawing has no text to quote", i_rating=5, v_rating=20, hardware=True),
    Chip("XH-2", "connector", (("B2B-XH-A(LF)(SN)", "JST"),), "Connector_Generic:Conn_01x02", "Connector_JST:JST_XH_B2B-XH-A_1x02_P2.50mm_Vertical",
         "JST XH catalogue p1 (3 A, 250 V)", i_rating=3, v_rating=250, hardware=True),
    Chip("TS-1187A", "switch", (("TS-1187A-B-A-B", "XKB"),), "Switch:SW_Push", "Button_Switch_SMD:SW_Push_1P1T_XKB_TS-1187A",
         "XKB TS-1187A drawing (12 V, 50 mA; pads on the same long side are joined)", i_rating=0.05, v_rating=12, hardware=True),
] + [Chip(f"HDR-{n}", "header", ((f"PZ254V-11-0{n}P", "XFCN"),), f"Connector_Generic:Conn_01x0{n}",
          f"Connector_PinHeader_2.54mm:PinHeader_1x0{n}_P2.54mm_Vertical", "standard 2.54 mm header; rating assumed 1 A", i_rating=1, v_rating=50, hardware=True)
     for n in (2, 3, 4, 5, 6)]
CHIPS: dict[str, Chip] = {c.key: c for c in _ALL}


def of_kind(kind: str) -> list[str]:
    return [c.key for c in _ALL if c.kind == kind]


def find(mpn: str, maker: str) -> Chip | None:
    return next((c for c in _ALL for n, m in c.parts if n == mpn and m.lower() in maker.lower()), None)
