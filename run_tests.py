"""
Table 4: paired comparisons of the plans on the same 1,000 resampled scenarios.
Wilcoxon signed-rank test on the conflict counts; McNemar's exact test on whether a scenario has
any conflict. Run after run_robust.py.     python src/run_tests.py
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from model import OUTPUTS

conflicts = pickle.load(open(OUTPUTS / "robust_conflicts.pkl", "rb"))
comparisons = [("Joint model, no cap", "Common-shift robust"), ("Joint model, no cap", "Per-flight robust"),
               ("Common-shift robust", "Per-flight robust"), ("FCFS", "Joint model, no cap")]
rows = []
for a, b in comparisons:
    A, B = conflicts[a], conflicts[b]
    only_a, only_b = int(((A > 0) & (B == 0)).sum()), int(((A == 0) & (B > 0)).sum())
    rows.append(dict(comparison=f"{a} vs {b}", mean_A=round(A.mean(), 2), mean_B=round(B.mean(), 2),
                     wilcoxon_p=wilcoxon(A, B).pvalue if np.any(A != B) else 1.0,
                     scenarios_only_A=only_a, scenarios_only_B=only_b,
                     mcnemar_p=binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0))
table = pd.DataFrame(rows)
table.to_csv(OUTPUTS / "paired_tests.csv", index=False)
print(table.to_string())
