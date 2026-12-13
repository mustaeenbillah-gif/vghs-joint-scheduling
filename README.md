# Robust joint stand–taxi scheduling at Hazrat Shahjalal International Airport (VGHS)

Code and data for the paper *Robust Multi-Objective Taxiway–Stand Scheduling on a Spatiotemporal
Graph: Evidence from Hazrat Shahjalal International Airport, Dhaka* (IEOM GCC 2027).

The model assigns every flight in the 06:00–10:00 morning peak of 10 December 2026 a stand, a
runway exit or entry, a short delay and a taxi route, as a 0-1 integer linear program solved with
SCIP through Google OR-Tools. It then asks how well such a plan holds up when flights are late,
and what it costs to make it robust.

## Layout

```
data/        input data (see below)
src/         code
outputs/     results, written by the scripts
```

| Script | Paper | What it does | Time |
|---|---|---|---|
| `src/build_network.py` | Section 4, Figure 1 | Builds the taxiway network from the AD 2-16 parking chart | seconds |
| `src/run_joint.py` | Section 5.1 | Solves the joint model for one weight α (default 0.6) | ~1 min |
| `src/run_robust.py` | Table 2, Figure 2 | FCFS, joint, capped, common-shift robust and per-flight robust plans, tested on 1,000 resampled delay scenarios | 10–15 min |
| `src/run_tests.py` | Table 4 | Wilcoxon and McNemar tests between the plans | seconds |
| `src/run_checks.py` | Table 5 | Robustness checks: scenario count, remote-stand penalty, remote-stand capacity | ~15 min |
| `src/run_pareto.py` | Table 3, Figure 3 | Best-known Pareto front (ε-constraint) and the weighted sum compared with it | 30–60 min |
| `src/make_figures.py` | Figures 1–3 | Draws the figures | seconds |

Shared code: `model.py` (options, constraints, objective), `delays.py` (delay scenarios and
conflict counting), `fcfs.py` (first-come-first-served baseline), `chart_scale.py` (chart pixels to metres).

## Running

Python 3.9 or later.

```
pip install -r requirements.txt
python src/build_network.py
python src/run_joint.py
python src/run_robust.py
python src/run_tests.py
python src/run_checks.py
python src/run_pareto.py
python src/make_figures.py
```

Run the commands from the repository root. `data/` already contains the network, so
`build_network.py` only needs re-running if you change it. The joint model at α = 0.6 should
give a normalised cost of 0.1934, proven optimal.

**Reproducibility.** The joint model has many plans of exactly equal cost (flights swapped
between equivalent stands), and SCIP may return a different one on another run or machine.
Costs of proven-optimal plans are reproduced exactly; conflict counts can differ slightly
(for example, a conflict in 66–68% of scenarios for the common-shift plan, 0.14 conflicts a day
for the per-flight plan in both runs). Solves that stop at their time limit (the two capped
plans, some Pareto points) can differ more.

## Data

| File | Content | Source |
|---|---|---|
| `schedule.csv` | 57 movements, 06:00–10:00, with aircraft size, seats and observed delay | FlightRadar24, 10 Dec 2026; seat maps |
| `stands.csv` | 40 stands with coordinates, size class and boarding-bridge flag | AIP Bangladesh, VGHS AD 2-16 |
| `turnaround_pairs.csv` | 8 aircraft that arrive and depart within the window | derived from the schedule |
| `network_nodes.csv`, `network_edges.csv` | Digitised taxiway network (117 nodes, 129 edges) | AD 2-16 chart |
| `exit_roll_times.json` | Time from threshold to each exit's holding point | estimated, see `build_network.py` |
| `AD2-16_parking_chart.png` | Chart used for digitising and for Figure 1 | AIP Bangladesh |

Taxi speeds, runway-exit times, waiting limits and remote-stand penalties are modelling
assumptions, set at the top of `model.py` and `build_network.py`.

## Model in brief

* **Decision:** x_o ∈ {0,1} for each option o (stand × exit/entry × delay × route); one per flight.
* **Rules:** one aircraft per taxiway node and on the runway per minute; no head-on traffic on edges
  of 40 s or more; one aircraft per stand at a time; turnarounds stay on one stand for at least
  30 min; stand at least as large as the aircraft; an uncapacitated remote stand keeps the model feasible.
* **Objective:** α(C1 + C2) + (1 − α)(C3 + C4), each min–max normalised (adapted from Du et al. 2026a):
  taxi time, hold time, passenger walking and size mismatch.
* **Robustness:** p_uv is the share of 100 per-flight delay scenarios in which aircraft u and v
  overlap. The expected conflicts Σ p_uv·w_uvs are capped at κ; κ = 0 gives the per-flight robust plan.

## AI assistance

Parts of this code were written with the help of an AI assistant (Claude, Anthropic). The authors
checked and tested all of it and take responsibility for it.
