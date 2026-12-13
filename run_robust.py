"""
Section 5.1 and Table 2: FCFS, the joint model, two capped plans, the common-shift robust plan
and the per-flight robust plan, each tested on 1,000 resampled delay scenarios and on the delays
observed on 10 December.
    python src/run_robust.py        (about 10-15 min)
Writes outputs/robust_plans.csv and outputs/robust_conflicts.pkl (conflicts per scenario, for the tests).
"""
import collections
import pickle
import time

import numpy as np
import pandas as pd

from delays import (arrival_delays, count_conflicts, departure_delays, observed, overlaps, sample,
                    stand_indicators, stand_intervals)
from fcfs import fcfs
from model import OUTPUTS, bounds, build_model, build_options, chosen, flights, summarise, weighted_objective

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

O = build_options()
norm = bounds(O)

# 100 scenarios to build the plans, 1,000 others (different seed) to test them
start, end = stand_intervals(*sample(100, seed=1))
overlap_share = overlaps(start, end).mean(0)                # p_uv: share of scenarios in which u and v overlap
test_overlap = overlaps(*stand_intervals(*sample(1000, seed=2)))
observed_overlap = overlaps(*stand_intervals(*observed()))

# common-shift scenarios: every arrival shifted by one percentile, every departure by one percentile
pct = [0.1, 0.3, 0.5, 0.7, 0.9]
qa, qd = np.quantile(arrival_delays, pct), np.quantile(departure_delays, pct)
shift_arr = np.array([[a] * len(flights) for a in qa for _ in qd])
shift_dep = np.array([[d] * len(flights) for _ in qa for d in qd])
common_shift_overlap = overlaps(*stand_intervals(shift_arr, shift_dep)).any(0)

rows, plans = [], {}


def evaluate(sel, name, extra=None):
    test = count_conflicts(O, sel, test_overlap)
    expected = count_conflicts(O, sel, overlap_share[None])[0]
    row = summarise(O, sel, name, norm, dict(
        expected_conflicts_build=round(expected, 2), conflicts_mean=round(test.mean(), 3),
        share_with_conflict=round((test > 0).mean(), 3),
        conflicts_10dec=int(count_conflicts(O, sel, observed_overlap)[0]), **(extra or {})))
    rows.append(row)
    plans[name] = sel
    log(row)
    return row


def solve(name, mode=None, cap=None, time_limit=300, hint=None):
    """mode None: joint model; 'common-shift': bar pairs that overlap in any shift scenario;
    'cap': expected conflicts sum(p_uv * w_uvs) <= cap, and bar pairs with p_uv > cap."""
    s, x, _ = build_model(O)
    s.Minimize(weighted_objective(s, x, O, norm, 0.6))
    if mode:
        y = stand_indicators(s, x, O)
        by_stand = collections.defaultdict(list)
        for (u, stand) in y:
            by_stand[stand].append(u)
        expected = []
        for stand, us in by_stand.items():
            for k, u in enumerate(us):
                for v in us[k + 1:]:
                    i, j = min(u, v), max(u, v)
                    if mode == "common-shift":
                        if common_shift_overlap[i, j]:
                            s.Add(y[(u, stand)] + y[(v, stand)] <= 1)
                    else:
                        p = overlap_share[i, j]
                        if p > cap + 1e-9:                        # valid cut
                            s.Add(y[(u, stand)] + y[(v, stand)] <= 1)
                        elif p > 0:
                            w = s.NumVar(0, 1, "")                # w = 1 when u and v share the stand
                            s.Add(w >= y[(u, stand)] + y[(v, stand)] - 1)
                            expected.append(p * w)
        if mode == "cap" and expected:
            s.Add(s.Sum(expected) <= cap + 1e-6)
    if hint is not None:
        s.SetHint(x, [1.0 if i in hint else 0.0 for i in range(len(O))])
    s.SetTimeLimit(int(time_limit * 1000))
    t = time.time()
    status = s.Solve()
    obj, bound = s.Objective().Value(), s.Objective().BestBound()
    return evaluate(chosen(x), name, dict(gap_pct=round(100 * (obj - bound) / max(abs(obj), 1e-9), 2),
                                          solve_s=round(time.time() - t, 1),
                                          status="optimal" if status == 0 else "time limit"))


evaluate(fcfs(O), "FCFS")
joint = solve("Joint model, no cap")
common = solve("Common-shift robust", mode="common-shift")
for fraction in [0.5, 0.25]:
    cap = fraction * joint["expected_conflicts_build"]
    warm = set(plans["Common-shift robust"]) if cap >= common["expected_conflicts_build"] - 1e-9 else None
    solve(f"Capped, E <= {cap:.2f}", mode="cap", cap=cap, time_limit=150, hint=warm)
solve("Per-flight robust", mode="cap", cap=0.0)

pd.DataFrame(rows).to_csv(OUTPUTS / "robust_plans.csv", index=False)
pickle.dump({name: count_conflicts(O, sel, test_overlap) for name, sel in plans.items()},
            open(OUTPUTS / "robust_conflicts.pkl", "wb"))
log("done")
