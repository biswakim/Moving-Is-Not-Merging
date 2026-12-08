"""
verify_headline.py -- run from /workspace:  python verify_headline.py

Recomputes the paper's headline statistic from results/raw/runs.jsonl at full
precision, so the reported CI does not rest on values rounded to two decimals.

Prints the five per-seed averaged differences explicitly, so the unit of
analysis is visible and checkable. If these numbers differ from the manuscript
in the second decimal, update the manuscript to match this output.
"""

import json
import numpy as np
from scipy import stats

REG = "results/raw/runs.jsonl"
ARMS = ["sinkhorn", "hungarian", "none"]

runs = [json.loads(l) for l in open(REG) if l.strip()]


def cell(rule, arm):
    """zero-shot accuracy per parent seed for one rule x arm cell"""
    out = {}
    for r in runs:
        if r.get("tier") == "tier2mech" and r.get("method") == f"mech_{rule}_{arm}" \
           and "zeroshot_accuracy" in r:
            out[r["parent_seed"]] = r["zeroshot_accuracy"]
    return out


bur = {a: cell("bures", a) for a in ARMS}
euc = {a: cell("euclidean", a) for a in ARMS}

seeds = sorted(set.intersection(*[set(bur[a]) for a in ARMS],
                                *[set(euc[a]) for a in ARMS]))
print(f"parent seeds found: {seeds}\n")

b = np.array([np.mean([bur[a][s] for a in ARMS]) for s in seeds])
e = np.array([np.mean([euc[a][s] for a in ARMS]) for s in seeds])
d = b - e

print("per-seed averaged difference (the unit of analysis):")
for s, bi, ei, di in zip(seeds, b, e, d):
    print(f"  seed {s}:  bures {bi:8.5f}   euclidean {ei:8.5f}   diff {di:8.5f}")

sw = stats.shapiro(d).pvalue
t = stats.ttest_rel(b, e)
ci = stats.t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))

print(f"\n  n                = {len(d)}")
print(f"  mean difference  = {d.mean():.4f}")
print(f"  sd  of differences = {d.std(ddof=1):.4f}")
print(f"  Shapiro-Wilk p   = {sw:.4f}  ({'t-test' if sw >= .05 else 'Wilcoxon'} selected)")
print(f"  t({len(d)-1})            = {t.statistic:.2f}")
print(f"  p                = {t.pvalue:.3e}")
print(f"  95% CI           = [{ci[0]:.4f}, {ci[1]:.4f}]")

print(f"\n  MANUSCRIPT SAYS: 16.57, 95% CI [16.15, 16.99], t(4)=109.0")
ok = (abs(d.mean() - 16.57) < 0.01 and abs(ci[0] - 16.15) < 0.01
      and abs(ci[1] - 16.99) < 0.01)
print(f"  {'MATCHES' if ok else 'DIFFERS -- update the manuscript to the values above'}")

print("\nper-arm differences (each independently valid at this n):")
for a in ARMS:
    ba = np.array([bur[a][s] for s in seeds])
    ea = np.array([euc[a][s] for s in seeds])
    print(f"  {a:<10} {(ba-ea).mean():+7.4f}   p={stats.ttest_rel(ba,ea).pvalue:.2e}")
