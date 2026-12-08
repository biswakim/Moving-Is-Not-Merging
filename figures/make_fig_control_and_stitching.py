"""Draws Figure 1 of the paper (fig_control_and_stitching.pdf) from the result tables in results/paper_tables/.

(a) Final accuracy of the fused child minus a control moved equally far from Parent B toward random
    weights, per parent pair, with mean and t 95% CI.
(b) Class split, independent pairs: accuracy on all 200 classes zero-shot and after full fine-tuning on
    1%, 10% or 100% of the images (mean and sd over 5 pairs).

Usage:  python figures/make_fig_control_and_stitching.py [output.pdf]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "paper_tables"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures" / "fig_control_and_stitching.pdf"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.dpi": 400})

ctrl = pd.read_csv(TABLES / "fusion_minus_random_control.csv")
tab = pd.read_csv(TABLES / "stitch_vs_budget_per_pair.csv", header=[0, 1], index_col=0)
ens = pd.read_csv(TABLES / "stitch_parents_ensemble.csv")

labels = {"same data": "same data", "class split, independent": "class split", "class split, shared": "split, shared init",
          "class split, 10% data": "split, 10% data", "class split, 5% data": "split, 5% data", "class split, 1% data": "split, 1% data"}
budgets = ["zero-shot", "1%", "10%", "100%"]
style = {"stitch": dict(c="#1a73e8", lw=2.0, ls="-", m="o", lab="stitched (paired Bures, ours)"),
         "randbranch": dict(c="#1a73e8", lw=1.0, ls="--", m="o", lab="stitched to random branch"),
         "fusion": dict(c="#a142f4", lw=1.0, ls="-", m="s", lab="best weight fusion"),
         "ramp_ctrl": dict(c="#80868b", lw=1.0, ls=":", m="s", lab="random-ramp control"),
         "parent": dict(c="#202124", lw=1.0, ls="-", m="^", lab="better parent")}

fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(width_ratios=[1.0, 1.25], wspace=0.42))

y = np.arange(len(ctrl))[::-1]
for yi, (_, r) in zip(y, ctrl.iterrows()):
    pts = json.loads(r.per_pair)
    axa.scatter(pts, yi + np.linspace(-0.14, 0.14, len(pts)), s=9, color="#9aa0a6", zorder=2, linewidths=0)
    axa.plot([r.lo, r.hi], [yi, yi], color="#1a73e8", lw=1.6, zorder=3)
    axa.scatter([r["diff"]], [yi], s=24, color="#1a73e8", zorder=4, marker="D")
axa.axvline(0, color="k", lw=0.8)
axa.set_yticks(y)
axa.set_yticklabels([labels[r] for r in ctrl.regime])
axa.set_xlabel("fused child minus random control\n(final accuracy, points)")
axa.set_xlim(-7.6, 0.8)
axa.set_ylim(-0.6, len(ctrl) - 0.4)
axa.set_title("Fusing toward Parent A loses to\nmoving toward random weights", loc="left")
axa.text(-0.55, 1.02, "a", transform=axa.transAxes, fontweight="bold", fontsize=10)

x = np.arange(len(budgets))
for n, st in style.items():
    M = np.array([tab[(n, b)].values for b in budgets])  # budgets x pairs
    axb.errorbar(x, M.mean(1), yerr=M.std(1, ddof=1), color=st["c"], lw=st["lw"], ls=st["ls"], marker=st["m"],
                 ms=3.5, capsize=2, label=st["lab"], zorder=3 if n == "stitch" else 2)
e = ens.ensemble.mean()
axb.axhline(e, color="#188038", lw=0.8, ls=(0, (1, 1)))
axb.text(1.0, e - 0.8, "ensemble (zero-shot)", fontsize=7, color="#188038", ha="center", va="top")
axb.set_xticks(x)
axb.set_xticklabels(budgets)
axb.set_xlabel("fine-tuning data (share of training images)")
axb.set_ylabel("accuracy, all 200 classes (%)")
axb.set_title("Stitching keeps Parent A's knowledge\nwhen data are scarce", loc="left")
axb.legend(loc="upper left", ncol=2, handlelength=2.0, columnspacing=0.8, borderaxespad=0.1)
axb.set_xlim(-0.25, 3.25)
axb.set_ylim(0, 56)
axb.set_yticks([0, 10, 20, 30, 40])
axb.text(-0.18, 1.02, "b", transform=axb.transAxes, fontweight="bold", fontsize=10)

fig.savefig(OUT)
print("saved", OUT)
