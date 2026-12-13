"""
Joint stand–taxi model for VGHS, solved as a 0-1 integer linear program.

Each flight chooses one *option*: a stand, a runway exit (arrival) or entry (departure), a short
delay, and the shortest taxi route between holding point and stand. Options are enumerated in
build_options(); build_model() adds the operating rules as linear constraints.

The model is adapted from Du et al. (2026a): same conflict rules, same four objectives and a
one-minute time step, but options instead of arc variables, a remote stand, turnaround rules and
our own size-mismatch scores.
"""
import collections
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

PARAMS = dict(
    start="06:00",              # time 0 of the planning window
    horizon_min=285,            # window length in minutes (06:00-10:45, so late pushbacks still fit)
    max_arrival_wait=3,         # min an arrival may wait at its exit holding point
    max_departure_hold=8,       # min a departure may be held on its stand
    min_turnaround=30,          # min an aircraft that arrives and departs stays on its stand
    remote_walk_m=1500,         # walking distance charged for the remote stand
    remote_extra_taxi_min=3,    # extra taxi time charged for the remote stand
    headon_min_edge_s=40,       # head-on rule applies to edges at least this long (s)
)
EXIT_ROLL_S = json.load(open(DATA / "exit_roll_times.json"))   # threshold to exit holding point (s)
EXITS = ["C", "N1", "N2"]       # exits towards the terminal for landings on runway 32
ENTRIES = ["S3", "S2"]          # runway entries for take-off on runway 32
REMOTE = "OVERFLOW"             # name of the remote stand in the option table
SIZE_RANK = {"S": 1, "M": 2, "L": 3}
MISMATCH = {0: 0.0, 1: 0.2, 2: 0.5}   # size-mismatch score by how many classes too large the stand is

# ---------------------------------------------------------------- data
flights = pd.read_csv(DATA / "schedule.csv")
stands = pd.read_csv(DATA / "stands.csv").set_index("stand")
pairs = pd.read_csv(DATA / "turnaround_pairs.csv")
network = pd.read_csv(DATA / "network_edges.csv")

start = pd.to_datetime(PARAMS["start"], format="%H:%M")
HORIZON = PARAMS["horizon_min"]
flights["t_sched"] = ((pd.to_datetime(flights["Scheduled Time"], format="%I:%M %p") - start)
                      .dt.total_seconds() // 60).astype(int)

dep_of_arrival = dict(zip(pairs.arr, pairs.dep))                 # flight number -> flight number
row_of_flight = {fn: i for i, fn in flights["Flight No."].items()}
bridge_stands = set(stands.index[stands.contact_bridge])

taxi_graph = nx.Graph()
for e in network.itertuples():
    taxi_graph.add_edge(e.u, e.v, t=e.time_s, kind=e.kind)
taxi_graph.remove_nodes_from([n for n in list(taxi_graph) if str(n).startswith("RWY")])  # no taxiing on the runway

_route_cache = {}


def route(a, b):
    """Shortest taxi route (by time) between two nodes."""
    if (a, b) not in _route_cache:
        _route_cache[(a, b)] = nx.shortest_path(taxi_graph, a, b, weight="t")
    return _route_cache[(a, b)]


def walk_route(path, start_s):
    """Follow a route from start_s (seconds). Returns the (node, minute) slots used, the long
    edges crossed with their direction and minutes (for the head-on rule), and the arrival time."""
    t = start_s
    slots = [(path[0], int(t // 60))]
    long_edges = []
    for a, b in zip(path, path[1:]):
        dt = taxi_graph[a][b]["t"]
        t_enter = t
        t += dt
        slots.append((b, int(t // 60)))
        if dt >= PARAMS["headon_min_edge_s"]:
            long_edges.append(((min(a, b), max(a, b)), (a, b), list(range(int(t_enter // 60), int(t // 60) + 1))))
    return slots, long_edges, t


# ---------------------------------------------------------------- options
def build_options():
    """Enumerate every option of every flight. Returns one row per option with its costs
    (C1 taxi min, C2 hold min, C3 passenger-metres walked, C4 size mismatch) and the resources it uses."""
    rows = []
    for f, fl in flights.iterrows():
        usable = [s for s in stands.index if SIZE_RANK[stands.loc[s, "size_class"]] >= SIZE_RANK[fl["size"]]]
        for stand in usable + [REMOTE]:
            if stand == REMOTE:
                walk, mismatch = PARAMS["remote_walk_m"], 1.0
                stand_node, extra_s = "T3L_T1", PARAMS["remote_extra_taxi_min"] * 60
            else:
                walk = stands.loc[stand, "dist_to_contact_centroid_m"]
                mismatch = MISMATCH[SIZE_RANK[stands.loc[stand, "size_class"]] - SIZE_RANK[fl["size"]]]
                stand_node, extra_s = stand, 0

            if fl.Operation == "Arrival":
                for exit_ in EXITS:
                    path = route("HP_" + exit_, stand_node)
                    for wait in range(PARAMS["max_arrival_wait"] + 1):
                        t_hp = (fl.t_sched + wait) * 60 + EXIT_ROLL_S[exit_]
                        slots, long_edges, t_end = walk_route(path, t_hp)
                        t_end += extra_s
                        rows.append(dict(
                            f=f, stand=stand, kind="arr", route=exit_, delay=wait,
                            taxi_min=(t_end - t_hp) / 60 + wait, walk=walk * fl.pax, comp=mismatch,
                            t_stand=int(math.ceil(t_end / 60)),
                            res=[(n, m) for n, m in slots if n not in stands.index] + [("RUNWAY", fl.t_sched + wait)],
                            spans=long_edges))
            else:
                for hold in range(PARAMS["max_departure_hold"] + 1):
                    for entry in ENTRIES:
                        t_push = (fl.t_sched + hold) * 60
                        slots, long_edges, t_end = walk_route(route(stand_node, "HP_" + entry), t_push + extra_s)
                        rows.append(dict(
                            f=f, stand=stand, kind="dep", route=entry, delay=hold,
                            taxi_min=(t_end - t_push) / 60, walk=walk * fl.pax, comp=mismatch,
                            t_stand=fl.t_sched + hold,
                            res=[(n, m) for n, m in slots if n not in stands.index] + [("RUNWAY", int(t_end // 60) + 1)],
                            spans=long_edges))
    O = pd.DataFrame(rows)
    O["C1"] = O.taxi_min
    O["C2"] = np.where(O.kind == "dep", O.delay, 0.0)
    O["C3"] = O.walk
    O["C4"] = O.comp
    return O


# ---------------------------------------------------------------- integer program
def build_model(O):
    """All constraints of the joint model. Returns (solver, x, options_by_flight)."""
    s = pywraplp.Solver.CreateSolver("SCIP")
    x = [s.BoolVar(f"x{i}") for i in range(len(O))]

    by_flight = collections.defaultdict(list)
    for i, f in enumerate(O.f):
        by_flight[f].append(i)
    for ix in by_flight.values():                       # one option per flight
        s.Add(sum(x[i] for i in ix) == 1)

    users = collections.defaultdict(list)               # taxiway nodes and runway: one aircraft per minute
    for i, res in enumerate(O.res):
        for key in set(res):
            users[key].append(i)
    for ix in users.values():
        if len(set(O.f.values[ix])) > 1:
            s.Add(sum(x[i] for i in ix) <= 1)

    directions = collections.defaultdict(lambda: collections.defaultdict(list))   # no head-on movement
    for i, spans in enumerate(O.spans):
        for edge, direction, minutes in spans:
            for t in minutes:
                directions[(edge, t)][direction].append(i)
    for by_dir in directions.values():
        if len(by_dir) == 2:
            (_, i1), (_, i2) = by_dir.items()
            z = s.BoolVar("")                            # z = 1: only the first direction may be used
            s.Add(sum(x[i] for i in i1) <= len(i1) * z)
            s.Add(sum(x[i] for i in i2) <= len(i2) * (1 - z))

    role = flights.role.to_dict()                        # stand occupancy, minute by minute
    occupancy = collections.defaultdict(list)
    for i, r in enumerate(O.itertuples()):
        if r.stand == REMOTE:
            continue
        minutes = range(r.t_stand, HORIZON) if role[r.f] in ("arr_only", "pair_arr") else range(0, r.t_stand)
        for t in minutes:
            occupancy[(r.stand, t)].append((1, x[i]))
    for arr_no, dep_no in dep_of_arrival.items():        # a turnaround stays on one stand
        fa, fd = row_of_flight[arr_no], row_of_flight[dep_no]
        for stand in set(O.stand[O.f == fa]) | set(O.stand[O.f == fd]):
            ia = [i for i in by_flight[fa] if O.stand.values[i] == stand]
            id_ = [i for i in by_flight[fd] if O.stand.values[i] == stand]
            s.Add(sum(x[i] for i in ia) == sum(x[i] for i in id_))
            if stand != REMOTE:
                # Count the pair once: the departure term covers [0, pushback), and this -1 term
                # cancels it before in-block, leaving the stand busy from in-block to pushback.
                for t in range(HORIZON):
                    occupancy[(stand, t)].extend((-1, x[i]) for i in ia)
        s.Add(sum(int(O.t_stand.values[i]) * x[i] for i in by_flight[fd])
              >= sum(int(O.t_stand.values[i]) * x[i] for i in by_flight[fa]) + PARAMS["min_turnaround"])
    for terms in occupancy.values():                     # one aircraft per stand at a time
        if sum(1 for c, _ in terms if c > 0) > 1:
            s.Add(sum(c * v for c, v in terms) <= 1)
    return s, x, by_flight


# ---------------------------------------------------------------- objective and results
def bounds(O):
    """Min-max bounds of each objective: best and worst option of every flight, summed (Du et al.)."""
    g = O.groupby("f")
    return {k: (g[k].min().sum(), g[k].max().sum()) for k in ["C1", "C2", "C3", "C4"]}


def linear_sum(s, x, coef):
    return s.Sum([float(c) * x[i] for i, c in enumerate(coef) if c != 0])


def weighted_objective(s, x, O, norm, alpha=0.6):
    """alpha * (C1n + C2n) + (1 - alpha) * (C3n + C4n), each term min-max normalised."""
    n = {k: (linear_sum(s, x, O[k].values) - lo) * (1.0 / (hi - lo)) for k, (lo, hi) in norm.items()}
    return alpha * (n["C1"] + n["C2"]) + (1 - alpha) * (n["C3"] + n["C4"])


def plan_cost(P, norm, alpha=0.6):
    n = {k: (P[k].sum() - lo) / (hi - lo) for k, (lo, hi) in norm.items()}
    return alpha * (n["C1"] + n["C2"]) + (1 - alpha) * (n["C3"] + n["C4"])


def chosen(x):
    """Indices of the options picked in the solution."""
    return [i for i in range(len(x)) if x[i].solution_value() > 0.5]


def summarise(O, sel, name, norm, extra=None):
    P = O.iloc[sel]
    row = dict(plan=name, cost=round(plan_cost(P, norm), 4),
               taxi_min=round(P.taxi_min.sum(), 1), hold_min=float(P.C2.sum()),
               taxi_plus_hold_min=round(P.C1.sum() + P.C2.sum(), 2),
               walk_pax_km=round(P.walk.sum() / 1000, 1), size_mismatch=round(P.comp.sum(), 1),
               remote_stand=int((P.stand == REMOTE).sum()), bridge_flights=int(P.stand.isin(bridge_stands).sum()))
    if extra:
        row.update(extra)
    return row
