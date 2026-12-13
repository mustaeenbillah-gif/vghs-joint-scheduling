"""
First-come-first-served baseline.

Flights are handled in scheduled order (arrivals before departures at the same minute). Each takes
the first option that clashes with nothing already planned, preferring the smallest delay, then a
real stand over the remote one, then the shortest walk, then the shortest taxi. The departure of a
turnaround must use the stand its arrival took. If nothing is clash-free, the first option is used.
"""
import collections

from model import HORIZON, PARAMS, REMOTE, dep_of_arrival, flights, row_of_flight

t_sched = flights.t_sched.to_dict()
role = flights.role.to_dict()


def fcfs(O):
    order = sorted(flights.index, key=lambda f: (t_sched[f], 0 if flights.loc[f, "Operation"] == "Arrival" else 1))
    by_flight = collections.defaultdict(list)
    for i, f in enumerate(O.f.values):
        by_flight[f].append(i)

    used = set()                                  # (node, minute) slots already taken
    directions = collections.defaultdict(set)     # (edge, minute) -> directions in use
    busy = collections.defaultdict(list)          # stand -> occupied intervals
    stand_for_departure = {}
    picks = {}

    def stand_interval(i):
        f, t = O.f.values[i], int(O.t_stand.values[i])
        if role[f] == "arr_only":
            return (t, HORIZON)
        if role[f] == "dep_only":
            return (0, t)
        if role[f] == "pair_arr":
            d = row_of_flight[dep_of_arrival[flights.loc[f, "Flight No."]]]
            return (t, max(t_sched[d], t + PARAMS["min_turnaround"]))
        return None                               # the departure of a pair is covered by its arrival

    for f in order:
        options = sorted(by_flight[f], key=lambda i: (O.delay.values[i], O.stand.values[i] == REMOTE,
                                                      O.walk.values[i], O.taxi_min.values[i]))
        if role[f] == "pair_dep":
            options = [i for i in options if O.stand.values[i] == stand_for_departure[f]]
        pick = None
        for i in options:
            if any(slot in used for slot in O.res.values[i]):
                continue
            if any((e, t) in directions and (directions[(e, t)] - {d})
                   for e, d, minutes in O.spans.values[i] for t in minutes):
                continue
            stand, iv = O.stand.values[i], stand_interval(i)
            if stand != REMOTE and iv is not None and any(a < iv[1] and iv[0] < b for a, b in busy[stand]):
                continue
            pick = i
            break
        if pick is None:
            pick = options[0]

        picks[f] = pick
        used.update(O.res.values[pick])
        for e, d, minutes in O.spans.values[pick]:
            for t in minutes:
                directions[(e, t)].add(d)
        stand, iv = O.stand.values[pick], stand_interval(pick)
        if stand != REMOTE and iv is not None:
            busy[stand].append(iv)
        if role[f] == "pair_arr":
            stand_for_departure[row_of_flight[dep_of_arrival[flights.loc[f, "Flight No."]]]] = stand
    return [picks[f] for f in flights.index]
