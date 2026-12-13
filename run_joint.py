"""
Solve the joint stand-taxi model for one weight alpha (default 0.6) and save the plan.
    python src/run_joint.py [alpha]
Expected at alpha = 0.6: cost 0.1934, taxi + hold 214 min, walking 1,967 pax-km, proven optimal.
"""
import sys
import time

from ortools.linear_solver import pywraplp

from model import OUTPUTS, bounds, build_model, build_options, chosen, flights, summarise, weighted_objective

alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
O = build_options()
norm = bounds(O)
print(f"{len(flights)} flights, {len(O)} options, alpha = {alpha}")

solver, x, _ = build_model(O)
solver.Minimize(weighted_objective(solver, x, O, norm, alpha))
solver.SetTimeLimit(600 * 1000)
t = time.time()
status = solver.Solve()
print("status:", "optimal" if status == pywraplp.Solver.OPTIMAL else status, f"({time.time() - t:.0f} s)")

sel = chosen(x)
for k, v in summarise(O, sel, f"joint, alpha={alpha}", norm).items():
    print(f"  {k}: {v}")

plan = O.iloc[sel][["f", "stand", "kind", "route", "delay", "taxi_min"]].copy()
plan.insert(0, "flight", flights.loc[plan.f, "Flight No."].values)
plan.drop(columns="f").to_csv(OUTPUTS / f"joint_plan_alpha{alpha}.csv", index=False)
