"""Fig. 3 and the seed table: test AUPRC / F1 per model.

Baselines: single run from artifacts/logs/final_results.csv (evaluate.py).
Attention variants: mean +- sd over seeds, parsed from artifacts/logs/seed_<model>_<seed>.log
(train.py's final test table, tau* frozen on validation).
Run from repo root: .venv/bin/python conference_paper_2/scripts/make_fig3.py
"""
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "artifacts/logs"
ROW = re.compile(r"^Illicit Activity\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)")

seeds = {}
for name, key in [("TemporalAML (Learnable Fourier)", "learnable"), ("Static-TGAT (Fixed Fourier)", "fixed"),
                  ("TemporalAML (Ablation: No Time)", "ablation")]:
    runs = []
    for log in sorted(LOGS.glob(f"seed_{key}_*.log")):
        m = [ROW.match(line) for line in log.read_text().splitlines()]
        m = [x for x in m if x]
        assert m, f"no final test row in {log}"
        tau, f1, p, r, auc, auprc = map(float, m[-1].groups())
        runs.append(dict(f1=f1, precision=p, recall=r, auc=auc, auprc=auprc))
    seeds[name] = {k: [float(np.mean([x[k] for x in runs])), float(np.std([x[k] for x in runs]))] for k in runs[0]}
    seeds[name]["n_seeds"] = len(runs)
(LOGS / "seed_summary.json").write_text(json.dumps(seeds, indent=2))
print(json.dumps(seeds, indent=2))

df = pd.read_csv(LOGS / "final_results.csv").set_index("Model")
order = ["RuleBasedHeuristic", "GCN (2-layer)", "GraphSAGE (2-layer)", "LSTM-GNN (GCN+LSTM)",
         "Static-TGAT (Fixed Fourier)", "TemporalAML (Ablation: No Time)", "TemporalAML (Learnable Fourier)"]
labels = ["Rule-based", "GCN", "GraphSAGE", "LSTM-GNN", "Static-TGAT\n(fixed Fourier)",
          "TemporalAML\n(no time)", "TemporalAML\n(learnable Fourier)"]
vals = [seeds[m]["auprc"][0] if m in seeds else float(df.loc[m, "AUPRC"]) for m in order]
errs = [seeds[m]["auprc"][1] if m in seeds else 0.0 for m in order]
colors = ["#9e9e9e"] * 4 + ["#4a6fa5"] * 3

plt.rcParams.update({"font.size": 9, "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "pdf.fonttype": 42})  # match the paper's Computer Modern
fig, ax = plt.subplots(figsize=(4.8, 3.0), dpi=300)
y = np.arange(len(order))
ax.barh(y, vals, xerr=errs, color=colors, capsize=2, ecolor="#333333")
for yi, v, e in zip(y, vals, errs):
    ax.text(v + e + 0.012, yi, f"{v:.3f}", va="center", fontsize=8)  # clear the error bar
ax.axvline(524 / 9973, ls="--", lw=0.8, color="grey")
ax.text(524 / 9973 + 0.008, -0.9, "chance (5.3%)", fontsize=7, color="grey", va="center")
ax.set_ylim(-1.2, len(order) - 0.4)  # room for the chance label below the bars
ax.set_yticks(y, labels, fontsize=8)
ax.set_xlabel(r"Test AUPRC (time steps 41$-$49)")  # cmr10 has no en dash
ax.set_xlim(0, 0.75)
fig.tight_layout()
fig.savefig(ROOT / "conference_paper_2/Figures/fig3_auprc.pdf")
