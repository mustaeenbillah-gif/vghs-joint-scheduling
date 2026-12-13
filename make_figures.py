"""
Figures 1-3 of the paper, saved to outputs/ as 300-dpi PNG files.
Run after build_network.py (Figure 1), run_robust.py (Figure 2) and run_pareto.py (Figure 3).
    python src/make_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from chart_scale import METRES_PER_PX_Y, RUNWAY_Y_PX, X_ANCHORS
from model import DATA, OUTPUTS

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

# ---- Figure 1: the digitised network drawn back on the chart
N = pd.read_csv(DATA / "network_nodes.csv")
E = pd.read_csv(DATA / "network_edges.csv")
along_to_px = lambda a: float(np.interp(a, X_ANCHORS[:, 1], X_ANCHORS[:, 0]))
offset_to_px = lambda o: RUNWAY_Y_PX + o / METRES_PER_PX_Y
pos = {r.node: (r.px, r.py) if not np.isnan(r.px) else (along_to_px(r.along_m), offset_to_px(r.offset_m))
       for r in N.itertuples()}

chart = Image.open(DATA / "AD2-16_parking_chart.png").convert("RGB")
k = 3                                                            # draw at 3x for smooth lines
big = chart.resize((chart.width * k, chart.height * k), Image.LANCZOS)
draw = ImageDraw.Draw(big)
colour = lambda kind: (None if kind == "runway" else (0, 150, 0) if kind == "stand lead-in"
                       else (255, 130, 0) if kind.startswith("apron lane") else (150, 0, 200) if kind.startswith("TWY T")
                       else (220, 0, 0))
for e in E.itertuples():
    if colour(e.kind):
        draw.line([tuple(k * v for v in pos[e.u]), tuple(k * v for v in pos[e.v])], fill=colour(e.kind), width=5)
for r in N.itertuples():
    x, y = pos[r.node]
    if r.kind == "holding":
        draw.rectangle([k * x - 9, k * y - 9, k * x + 9, k * y + 9], fill=(0, 70, 255))
    if r.kind == "stand":
        draw.ellipse([k * x - 6, k * y - 6, k * x + 6, k * y + 6], fill=(0, 150, 0))
big.crop((k * 290, k * 215, k * 1630, k * 700)).save(OUTPUTS / "fig1_network_on_chart.png")

# ---- Figure 2: cost against conflicts in the resampled scenarios
r = pd.read_csv(OUTPUTS / "robust_plans.csv").set_index("plan")
capped = [p for p in r.index if p.startswith("Capped")][0]       # the looser cap (half the joint plan's E)
markers = [("FCFS", "FCFS", "s", "#7f7f7f", (-8, 8)),
           ("Joint model (Du), no cap", "Joint model, no cap", "o", "#1f77b4", (-8, -14)),
           (capped.replace("<=", "≤"), capped, "v", "#9467bd", (7, 4)),
           ("Common-shift robust (Dönmez-style)", "Common-shift robust", "D", "#d62728", (7, -12)),
           ("Per-flight robust, E = 0", "Per-flight robust", "^", "#2ca02c", (7, 5))]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for label, plan, m, c, offset in markers:
    if plan not in r.index:
        continue
    q = r.loc[plan]
    ax.scatter(q.conflicts_mean, q.cost, marker=m, color=c, s=34, zorder=3, label=label)
    ax.annotate(f"P={q.share_with_conflict:.2f}, day={int(q.conflicts_10dec)}", (q.conflicts_mean, q.cost),
                textcoords="offset points", xytext=offset, fontsize=6.5, color=c,
                ha="left" if offset[0] > 0 else "right")
ax.set_xlabel("Stand conflicts per day (mean, resampled scenarios)")
ax.set_ylabel("Cost (normalised, α = 0.6)")
ax.legend(fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax.margins(0.15)
fig.savefig(OUTPUTS / "fig2_cost_vs_conflicts.png")
plt.close(fig)

# ---- Figure 3: best-known front and Du's weighted-sum plans
front = pd.read_csv(OUTPUTS / "pareto_front.csv").sort_values("T")
ws = pd.read_csv(OUTPUTS / "weighted_sum_vs_front.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(front["T"], front["S"], "-o", color="#1f77b4", ms=3.5, lw=1.2, label="Best-known Pareto front")
ax.scatter(ws.T_weighted, ws.S_weighted, marker="D", color="#d62728", s=22, zorder=3, label="Du weighted sum")
label_at = {1.0: (210, 1.95), 0.8: (236, 0.80), 0.6: (252, 0.66), 0.4: (268, 0.52), 0.2: (284, 0.38), 0.0: (370, 0.36)}
for q in ws.itertuples():
    ax.annotate(f"α={q.alpha:g}", (q.T_weighted, q.S_weighted), xytext=label_at[round(q.alpha, 1)], fontsize=6.5,
                color="#d62728", arrowprops=dict(arrowstyle="-", lw=0.4, color="#d62728", shrinkA=1, shrinkB=3))
ax.set_xlabel("Time cost T (taxi + hold, min)")
ax.set_ylabel("Space cost S (scaled)")
ax.legend(fontsize=7, frameon=False)
fig.savefig(OUTPUTS / "fig3_pareto_front.png")
plt.close(fig)
print("figures written to", OUTPUTS)
