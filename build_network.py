"""
Build the VGHS taxiway network from the AD 2-16 aircraft parking/docking chart (AIP AMDT 03/26).

Node positions were read off the chart in pixels. Along the runway the chart is not drawn to a
uniform scale, so pixel x is converted to distance from threshold 14 by piecewise-linear
interpolation through points whose distance is known (stand coordinates from the AIP and the two
thresholds). Across the runway the scale is uniform, at 2.85 m per pixel.

Writes data/network_nodes.csv, data/network_edges.csv and data/exit_roll_times.json.
Run from the repository root:  python src/build_network.py
"""
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from chart_scale import px_to_along, px_to_offset

DATA = Path(__file__).resolve().parent.parent / "data"

RUNWAY_LENGTH = 3207.0     # threshold 14 to threshold 32 along the chart (m)
TAXI_SPEED = 8.0           # m/s on taxiways (assumed)
APRON_SPEED = 4.0          # m/s on apron lanes and T-links (assumed)
SOURCE = "AD 2-16 chart, digitised"


# Pixel positions read off the chart.
# RWY_* runway points, HP_* holding points, PAR_* parallel taxiway, the rest apron lanes.
PIXELS = {
    "RWY14": (313, 690), "RWY_N2": (318, 690), "RWY_N1": (720, 690), "RWY_CW": (940, 690),
    "RWY_CE": (1105, 690), "RWY_S1": (1160, 690), "RWY_S2": (1295, 690), "RWY_S3": (1552, 690),
    "RWY32": (1558, 690),
    "HP_N2": (318, 612), "HP_N1": (555, 617), "HP_C": (1034, 612), "HP_S1": (1248, 608),
    "HP_S2": (1388, 615), "HP_S3": (1552, 580), "C_Y": (1034, 640),
    "PAR_N2": (318, 497), "PAR_N1": (537, 497), "PAR_T9": (810, 497), "PAR_C": (1034, 497),
    "PAR_T6": (1148, 500), "PAR_T5": (1262, 500), "PAR_T4": (1325, 500), "PAR_T3": (1400, 500),
    "PAR_T2": (1480, 500), "PAR_S3": (1552, 500),
    "CARGO_T10": (537, 420), "DLANE_W": (537, 447), "CLANE_W": (810, 440), "CLANE_C": (1034, 440),
    "CLANE_E": (1135, 440), "T3L_T6": (1148, 460), "T3L_T5": (1262, 460), "T3L_T4": (1325, 460),
    "T3L_T3": (1400, 460), "T3L_T2": (1480, 460), "T3L_T1": (1552, 460),
}


def node_kind(name):
    if name.startswith("RWY"):
        return "runway"
    if name.startswith("HP_"):
        return "holding"
    if name.startswith(("CARGO", "DLANE", "CLANE", "T3L")):
        return "apron"
    return "taxiway"


nodes = {}
for name, (x, y) in PIXELS.items():
    along = 0.0 if name == "RWY14" else RUNWAY_LENGTH if name == "RWY32" else px_to_along(x)
    offset = 0.0 if name.startswith("RWY") else px_to_offset(y)
    nodes[name] = dict(node=name, along_m=along, offset_m=offset, kind=node_kind(name), source=SOURCE, px=x, py=y)

edges = []


def add_edge(u, v, kind, speed, curve=1.0):
    """Straight-line length between the nodes, times a factor for curved segments."""
    a, b = nodes[u], nodes[v]
    length = math.hypot(a["along_m"] - b["along_m"], a["offset_m"] - b["offset_m"]) * curve
    edges.append(dict(u=u, v=v, kind=kind, length_m=round(length, 1), time_s=round(length / speed, 1),
                      bidirectional=True, source=SOURCE))


runway = ["RWY14", "RWY_N2", "RWY_N1", "RWY_CW", "RWY_CE", "RWY_S1", "RWY_S2", "RWY_S3", "RWY32"]
for a, b in zip(runway, runway[1:]):
    add_edge(a, b, "runway", TAXI_SPEED)

# runway exits and entries
add_edge("RWY_N2", "HP_N2", "exit/entry TWY N2", TAXI_SPEED)
add_edge("HP_N2", "PAR_N2", "exit/entry TWY N2", TAXI_SPEED)
add_edge("RWY_N1", "HP_N1", "rapid exit TWY N1", TAXI_SPEED, 1.15)
add_edge("HP_N1", "PAR_N1", "rapid exit TWY N1", TAXI_SPEED, 1.05)
add_edge("RWY_CW", "C_Y", "TWY C (west arm)", TAXI_SPEED, 1.1)
add_edge("RWY_CE", "C_Y", "TWY C (east arm)", TAXI_SPEED, 1.1)
add_edge("C_Y", "HP_C", "TWY C", TAXI_SPEED)
add_edge("HP_C", "PAR_C", "TWY C", TAXI_SPEED)
add_edge("RWY_S1", "HP_S1", "rapid exit TWY S1", TAXI_SPEED, 1.15)
add_edge("HP_S1", "PAR_T5", "rapid exit TWY S1", TAXI_SPEED, 1.05)
add_edge("RWY_S2", "HP_S2", "rapid exit TWY S2", TAXI_SPEED, 1.15)
add_edge("HP_S2", "PAR_T3", "rapid exit TWY S2", TAXI_SPEED, 1.05)
add_edge("RWY_S3", "HP_S3", "exit/entry TWY S3", TAXI_SPEED)
add_edge("HP_S3", "PAR_S3", "exit/entry TWY S3", TAXI_SPEED)

# parallel taxiway
parallel = ["PAR_N2", "PAR_N1", "PAR_T9", "PAR_C", "PAR_T6", "PAR_T5", "PAR_T4", "PAR_T3", "PAR_T2", "PAR_S3"]
for a, b in zip(parallel, parallel[1:]):
    add_edge(a, b, "TWY N/S (parallel)", TAXI_SPEED)

# links into the aprons and the apron lanes
add_edge("PAR_N1", "CARGO_T10", "TWY T10", APRON_SPEED)
add_edge("CARGO_T10", "DLANE_W", "apron lane", APRON_SPEED)
add_edge("PAR_T9", "CLANE_W", "TWY T9", APRON_SPEED)
add_edge("PAR_C", "CLANE_C", "TWY T7 (C into apron)", APRON_SPEED)
add_edge("CLANE_W", "CLANE_C", "apron lane", APRON_SPEED)
add_edge("CLANE_C", "CLANE_E", "apron lane", APRON_SPEED)
add_edge("CLANE_E", "T3L_T6", "apron lane", APRON_SPEED)
add_edge("PAR_T6", "T3L_T6", "TWY T6", APRON_SPEED)
east_lane = ["T3L_T6", "T3L_T5", "T3L_T4", "T3L_T3", "T3L_T2", "T3L_T1"]
for a, b in zip(east_lane, east_lane[1:]):
    add_edge(a, b, "apron lane (T3 apron)", APRON_SPEED)
for lane_pt, par_pt in [("T3L_T5", "PAR_T5"), ("T3L_T4", "PAR_T4"), ("T3L_T3", "PAR_T3"),
                        ("T3L_T2", "PAR_T2"), ("T3L_T1", "PAR_S3")]:
    add_edge(lane_pt, par_pt, "TWY T-link", APRON_SPEED)

# Stands: placed at their AIP coordinates and hooked onto their apron lane.
stands = pd.read_csv(DATA / "stands.csv").set_index("stand")


def lane_of(stand):
    if stand in ("D12", "D13"):
        return "cargo", ["CARGO_T10"]
    if stand.startswith("D"):
        return "dlane", ["DLANE_W"]
    if stand.startswith("C"):
        return "clane", ["CLANE_W", "CLANE_C", "CLANE_E"]
    return "t3lane", east_lane


lanes = {}
for stand, row in stands.iterrows():
    lane, chain = lane_of(stand)
    lanes.setdefault(lane, {"chain": chain, "points": []})["points"].append((row.along_m, stand))
    nodes[stand] = dict(node=stand, along_m=row.along_m, offset_m=row.offset_m, kind="stand",
                        source="AIP stand coordinates", px=np.nan, py=np.nan)

for lane in lanes.values():
    # a lane point level with each stand, then rebuild the lane through all points in order
    offset = nodes[lane["chain"][0]]["offset_m"]
    points = [(nodes[c]["along_m"], c) for c in lane["chain"]]
    for along, stand in lane["points"]:
        lp = f"LANE_{stand}"
        nodes[lp] = dict(node=lp, along_m=along, offset_m=offset, kind="apron", source="lane point at stand",
                         px=np.nan, py=np.nan)
        points.append((along, lp))
        add_edge(lp, stand, "stand lead-in", APRON_SPEED)
    chain = set(lane["chain"])
    edges[:] = [e for e in edges if not (e["u"] in chain and e["v"] in chain and e["kind"].startswith("apron lane"))]
    points.sort()
    for (_, a), (_, b) in zip(points, points[1:]):
        add_edge(a, b, "apron lane", APRON_SPEED)

N = pd.DataFrame(nodes.values())
E = pd.DataFrame(edges)

# every taxiway and stand node must be reachable without using the runway
G = nx.Graph()
G.add_edges_from(zip(E.u, E.v))
G.remove_nodes_from([n for n in list(G) if n.startswith("RWY")])
assert nx.is_connected(G), "taxi network is not connected"

N.round(1).to_csv(DATA / "network_nodes.csv", index=False)
E.to_csv(DATA / "network_edges.csv", index=False)


# Time from crossing the threshold to reaching each exit's holding point (landing on runway 32):
# 25 s over the threshold, then the remaining runway at 22 m/s from touchdown 400 m in,
# then the exit at 12 m/s (8 m/s for the right-angle exit N2).
def edge_length(u, v):
    return E[((E.u == u) & (E.v == v)) | ((E.u == v) & (E.v == u))].length_m.iloc[0]


touchdown = RUNWAY_LENGTH - 400
roll = {
    "C": 25 + (touchdown - nodes["RWY_CE"]["along_m"]) / 22 + (edge_length("RWY_CE", "C_Y") + edge_length("C_Y", "HP_C")) / 12,
    "N1": 25 + (touchdown - nodes["RWY_N1"]["along_m"]) / 22 + edge_length("RWY_N1", "HP_N1") / 12,
    "N2": 25 + (touchdown - nodes["RWY_N2"]["along_m"]) / 22 + edge_length("RWY_N2", "HP_N2") / 8,
}
roll = {k: int(round(v)) for k, v in roll.items()}
json.dump(roll, open(DATA / "exit_roll_times.json", "w"), indent=1)

print(f"{len(N)} nodes, {len(E)} edges; threshold-to-holding-point times (s): {roll}")
