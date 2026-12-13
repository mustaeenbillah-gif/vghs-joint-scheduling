"""
Section 5.4 and Table 5: checks on the per-flight robust plan.
  A. built on 25 sampled scenarios instead of 100 (the same count as the common-shift plan)
  B. lighter and heavier remote-stand penalties (joint and per-flight plan for each)
  C. at most 2 (or 0) aircraft on the remote stand
    python src/run_checks.py        (about 15 min)
Writes outputs/robustness_checks.csv. Costs are only comparable within one penalty setting,
because the normalisation bounds change with the penalty.
"""
import time

import pandas as pd

import model
from delays import AIRCRAFT, bar_shared_stands, count_conflicts, overlaps, sample, stand_intervals
from model import OUTPUTS, REMOTE, bounds, build_model, build_options, chosen, summarise, weighted_objective

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

share_100 = overlaps(*stand_intervals(*sample(100, seed=1))).mean(0)
share_25 = overlaps(*stand_intervals(*sample(25, seed=1))).mean(0)
test_overlap = overlaps(*stand_intervals(*sample(1000, seed=2)))
rows = []


def solve(name, O, norm, share=None, remote_max=None, penalty="base (1,500 m, +3 min)", time_limit=300):
    s, x, _ = build_model(O)
    s.Minimize(weighted_objective(s, x, O, norm, 0.6))
    if share is not None:
        bar_shared_stands(s, x, O, share)
    if remote_max is not None:
        reps = {rep for rep, *_ in AIRCRAFT}
        on_remote = [i for i, (f, st) in enumerate(zip(O.f.values, O.stand.values)) if st == REMOTE and f in reps]
        s.Add(s.Sum([x[i] for i in on_remote]) <= remote_max)
    s.SetTimeLimit(time_limit * 1000)
    t = time.time()
    status = s.Solve()
    if status not in (0, 1):
        row = dict(plan=name, penalty=penalty, status="infeasible" if status == 2 else f"status {status}",
                   solve_s=round(time.time() - t, 1))
    else:
        sel = chosen(x)
        c = count_conflicts(O, sel, test_overlap)
        row = summarise(O, sel, name, norm, dict(penalty=penalty, conflicts_mean=round(c.mean(), 3),
                                                 share_with_conflict=round((c > 0).mean(), 3),
                                                 solve_s=round(time.time() - t, 1),
                                                 status="optimal" if status == 0 else "time limit"))
    rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUTS / "robustness_checks.csv", index=False)
    log(row)


O = build_options()
norm = bounds(O)
solve("A: per-flight, 25 scenarios", O, norm, share=share_25)
solve("C: per-flight, remote <= 2", O, norm, share=share_100, remote_max=2)
solve("C: per-flight, remote = 0", O, norm, share=share_100, remote_max=0)

for label, walk, extra in [("light (750 m, +1 min)", 750, 1), ("heavy (3,000 m, +6 min)", 3000, 6)]:
    model.PARAMS["remote_walk_m"], model.PARAMS["remote_extra_taxi_min"] = walk, extra
    O = build_options()
    norm = bounds(O)
    solve("B: joint", O, norm, penalty=label)
    solve("B: per-flight", O, norm, share=share_100, penalty=label)
log("done")
