"""
Section 5.2 and Table 3: best-known Pareto front of time cost T against space cost S
(epsilon-constraint method), and Du's weighted sum compared with it at the same time cost.
    python src/run_pareto.py        (about 30-60 min; some solves stop at their time limit)

T = C1 + C2 (taxi + hold, min).  S = (C3 - C3*)/r3 + (C4 - C4*)/r4, scaled by the ranges of a payoff
table of three single-objective optima. A small delta * T term breaks ties towards lower T.
Writes outputs/pareto_all.csv, pareto_front.csv, weighted_sum_vs_front.csv and pareto_scaling.json.
"""
import json
import time

import numpy as np
import pandas as pd

from model import OUTPUTS, bounds, build_model, build_options, chosen, linear_sum, weighted_objective

t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

O = build_options()
norm = bounds(O)
T_coef = O.C1.values + O.C2.values


def total(sel, coef):
    return float(coef[sel].sum())


def solve(objective, max_T=None, time_limit=90, hint=None):
    s, x, _ = build_model(O)
    if max_T is not None:
        s.Add(linear_sum(s, x, T_coef) <= max_T + 1e-6)
    if hint is not None:
        s.SetHint(x, [1.0 if i in hint else 0.0 for i in range(len(O))])
    s.Minimize(objective(s, x))
    s.SetTimeLimit(int(time_limit * 1000))
    t = time.time()
    s.Solve()
    obj, bound = s.Objective().Value(), s.Objective().BestBound()
    return chosen(x), dict(gap=round(100 * (obj - bound) / max(abs(obj), 1e-9), 3), secs=round(time.time() - t, 1))


# payoff table: minimise T, C3 and C4 one at a time
payoff, payoff_plan = {}, {}
for key, coef in [("T", T_coef), ("C3", O.C3.values), ("C4", O.C4.values)]:
    sel, info = solve(lambda s, x, c=coef: linear_sum(s, x, c), time_limit=480 if key == "C4" else 120,
                      hint=set(payoff_plan["C3"]) if key == "C4" else None)
    payoff_plan[key] = sel
    payoff[key] = dict(T=total(sel, T_coef), C3=total(sel, O.C3.values), C4=total(sel, O.C4.values), **info)
    log("payoff", key, payoff[key])

T_min = min(p["T"] for p in payoff.values())
T_nadir = max(p["T"] for p in payoff.values())
c3_min = min(p["C3"] for p in payoff.values())
r3 = max(p["C3"] for p in payoff.values()) - c3_min
c4_min = min(p["C4"] for p in payoff.values())
r4 = max(p["C4"] for p in payoff.values()) - c4_min
S_coef = O.C3.values / r3 + O.C4.values / r4
S_offset = c3_min / r3 + c4_min / r4
json.dump(dict(T_min=T_min, T_nadir=T_nadir, r3=r3, r4=r4, c3_min=c3_min, c4_min=c4_min, payoff=payoff),
          open(OUTPUTS / "pareto_scaling.json", "w"), indent=1)


def space(sel):
    return total(sel, S_coef) - S_offset


DELTA = 1e-3


def space_objective(s, x):
    return linear_sum(s, x, S_coef) + (DELTA / (T_nadir - T_min)) * linear_sum(s, x, T_coef)


def eps_solve(eps, time_limit=90):
    return solve(space_objective, max_T=eps, time_limit=time_limit)


points = []
# the two ends, found lexicographically
sel_T, _ = solve(lambda s, x: linear_sum(s, x, T_coef), time_limit=120)
sel, info = eps_solve(total(sel_T, T_coef), time_limit=120)
points.append(dict(method="end: min T", eps=total(sel_T, T_coef), T=total(sel, T_coef), S=space(sel), **info))
log(points[-1])
sel, info = solve(space_objective, time_limit=120)
T_end = total(sel, T_coef)
points.append(dict(method="end: min S", eps=np.nan, T=T_end, S=space(sel), **info))
log(points[-1])

# six interior points with evenly spaced epsilon
for eps in np.linspace(points[0]["T"], T_end, 8)[1:-1]:
    sel, info = eps_solve(eps)
    points.append(dict(method="epsilon", eps=eps, T=total(sel, T_coef), S=space(sel), **info))
    log(points[-1])

# Du's weighted sum, and the front re-solved at each weighted-sum time cost
weighted = []
for alpha in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    sel_w, info_w = solve(lambda s, x, a=alpha: weighted_objective(s, x, O, norm, a), time_limit=120)
    T_w, S_w = total(sel_w, T_coef), space(sel_w)
    sel_f, info_f = eps_solve(T_w)
    S_f = space(sel_f)
    P = O.iloc[sel_w]
    points.append(dict(method=f"weighted sum (Du) a={alpha}", eps=np.nan, T=T_w, S=S_w, **info_w))
    points.append(dict(method=f"epsilon matched to a={alpha}", eps=T_w, T=total(sel_f, T_coef), S=S_f, **info_f))
    weighted.append(dict(alpha=alpha, T_weighted=round(T_w, 2), S_weighted=round(S_w, 4),
                         walk_pax_km=round(P.walk.sum() / 1000, 1), size_mismatch=round(P.comp.sum(), 1),
                         S_front_same_T=round(S_f, 4), excess_S_pct=round(100 * (S_w - S_f) / max(S_f, 1e-9), 1),
                         weighted_gap=info_w["gap"], front_gap=info_f["gap"]))
    log(weighted[-1])

D = pd.DataFrame(points)
D.to_csv(OUTPUTS / "pareto_all.csv", index=False)
# best-known front: the plans no other computed plan dominates
front = [r for _, r in D.iterrows()
         if not ((D["T"] <= r["T"] + 1e-6) & (D["S"] <= r["S"] + 1e-6)
                 & ((D["T"] < r["T"] - 1e-6) | (D["S"] < r["S"] - 1e-6))).any()]
front = pd.DataFrame(front).sort_values("T")
front = front[~front[["T", "S"]].round(6).duplicated()]
front.to_csv(OUTPUTS / "pareto_front.csv", index=False)
pd.DataFrame(weighted).to_csv(OUTPUTS / "weighted_sum_vs_front.csv", index=False)
log("done:", len(front), "plans on the best-known front")
