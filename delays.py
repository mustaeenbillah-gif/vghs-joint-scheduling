"""
Delay scenarios and stand-conflict counting.

An "aircraft" here is one stand occupation: a turnaround (arrival + departure on the same stand)
counts once. In each scenario every flight gets a delay drawn independently from the delays
observed on the day (22 arrival and 28 departure values). A stand conflict is a pair of aircraft
on the same stand (not the remote stand) whose occupation intervals overlap. No tactical stand
change is allowed in the count.
"""
import collections

import numpy as np

from model import PARAMS, REMOTE, dep_of_arrival, flights, row_of_flight

IN_BLOCK_MIN = 3     # minutes from reaching the stand area to in-block

t_sched = flights.t_sched.to_dict()
role = flights.role.to_dict()

AIRCRAFT = []        # (representative flight, kind, arrival row, departure row)
for f in flights.index:
    if role[f] == "arr_only":
        AIRCRAFT.append((f, "arr", f, None))
    elif role[f] == "dep_only":
        AIRCRAFT.append((f, "dep", None, f))
    elif role[f] == "pair_arr":
        AIRCRAFT.append((f, "pair", f, row_of_flight[dep_of_arrival[flights.loc[f, "Flight No."]]]))
N_AIRCRAFT = len(AIRCRAFT)

arrival_delays = flights.loc[flights.Operation == "Arrival", "actual_delay"].dropna().values
departure_delays = flights.loc[flights.Operation == "Departure", "actual_delay"].dropna().values


def sample(n_scenarios, seed):
    """Independent per-flight delays (minutes), shape [scenarios, flights] for arrivals and departures."""
    rng = np.random.default_rng(seed)
    n = len(flights)
    return rng.choice(arrival_delays, (n_scenarios, n)), rng.choice(departure_delays, (n_scenarios, n))


def observed():
    """The delays actually observed on 10 December (flights without an actual time: zero)."""
    d = flights.actual_delay.fillna(0).values[None, :]
    return d, d


def stand_intervals(arr_delay, dep_delay):
    """Start and end of each aircraft's stand occupation in every scenario, shape [scenarios, aircraft].
    Aircraft parked before the window start at -inf; aircraft staying after it end at +inf."""
    n = arr_delay.shape[0]
    start = np.full((n, N_AIRCRAFT), -1e9)
    end = np.full((n, N_AIRCRAFT), 1e9)
    for u, (_, kind, a, d) in enumerate(AIRCRAFT):
        if a is not None:
            start[:, u] = t_sched[a] + IN_BLOCK_MIN + arr_delay[:, a]
        if d is not None:
            end[:, u] = t_sched[d] + dep_delay[:, d]
        if kind == "pair":
            end[:, u] = np.maximum(end[:, u], start[:, u] + PARAMS["min_turnaround"])
    return start, end


def overlaps(start, end):
    """overlap[s, u, v] is True when aircraft u and v would be on a shared stand at the same time."""
    return (start[:, :, None] < end[:, None, :]) & (start[:, None, :] < end[:, :, None])


def stands_of(O, sel):
    stand = {O.f.values[i]: O.stand.values[i] for i in sel}
    return [stand[rep] for rep, *_ in AIRCRAFT]


def count_conflicts(O, sel, overlap):
    """Number of stand conflicts of a plan in each scenario."""
    st = stands_of(O, sel)
    c = np.zeros(overlap.shape[0])
    for u in range(N_AIRCRAFT):
        for v in range(u + 1, N_AIRCRAFT):
            if st[u] == st[v] and st[u] != REMOTE:
                c += overlap[:, u, v]
    return c


def stand_indicators(s, x, O):
    """y[(aircraft, stand)] = 1 when that aircraft is on that stand (sum of its options there)."""
    groups = collections.defaultdict(list)
    aircraft_of = {rep: u for u, (rep, *_) in enumerate(AIRCRAFT)}
    for i, (f, stand) in enumerate(zip(O.f.values, O.stand.values)):
        if f in aircraft_of and stand != REMOTE:
            groups[(aircraft_of[f], stand)].append(i)
    return {k: s.Sum([x[i] for i in v]) for k, v in groups.items()}


def bar_shared_stands(s, x, O, overlap_share):
    """Per-flight robust plan: no two aircraft that overlap in any scenario may share a stand."""
    y = stand_indicators(s, x, O)
    by_stand = collections.defaultdict(list)
    for (u, stand) in y:
        by_stand[stand].append(u)
    for stand, us in by_stand.items():
        for k, u in enumerate(us):
            for v in us[k + 1:]:
                if overlap_share[min(u, v), max(u, v)] > 0:
                    s.Add(y[(u, stand)] + y[(v, stand)] <= 1)
