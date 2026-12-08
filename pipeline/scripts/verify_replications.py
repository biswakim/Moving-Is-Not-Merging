"""
verify_replications.py  --  run from /workspace:  python verify_replications.py

The main CIFAR-100 result was corrected to pair at the parent-seed level:

    "Averaging the three alignment arms within each parent seed and pairing
     across seeds, Bures interpolation reaches 19.96% against Euclidean's
     3.39%, a difference of 16.57 points (95% CI [16.15,16.99], t(4)=109.0)"

The replication settings still say "Pooled", which treats the 15 arm-by-seed
values as independent -- the same pseudoreplication that was corrected for
CIFAR. This recomputes them the same way so the paper is internally
consistent.

Reports, per setting: the per-seed averaged differences, the paired test,
and a 95% CI. Replace the "Pooled ... d = ..." sentences with this output.
"""

import json
import numpy as np
from scipy import stats

REG = "results/raw/runs.jsonl"
ARMS = ["sinkhorn", "hungarian", "none"]

# tier tag -> human label, as used in the appendix
SETTINGS = {
    "tier2mech_tin":   "Tiny-ImageNet",
    "tier2mech_width": "Width-heterogeneous",
    "tier2mech_large": "13x larger parents",
    "tier2mech":       "CIFAR-100 anchor (control: should match 16.57)",
}

runs = [json.loads(l) for l in open(REG) if l.strip()]


def cell(tier, rule, arm):
    out = {}
    for r in runs:
        if r.get("tier") == tier and r.get("method") == f"mech_{rule}_{arm}" \
           and "zeroshot_accuracy" in r:
            out[r["parent_seed"]] = r["zeroshot_accuracy"]
    return out


for tier, label in SETTINGS.items():
    bur = {a: cell(tier, "bures", a) for a in ARMS}
    euc = {a: cell(tier, "euclidean", a) for a in ARMS}
    if not all(bur[a] for a in ARMS) or not all(euc[a] for a in ARMS):
        print(f"\n### {label}: no rows found for tier '{tier}' -- check the tag\n")
        continue

    seeds = sorted(set.intersection(*[set(bur[a]) for a in ARMS],
                                    *[set(euc[a]) for a in ARMS]))
    b = np.array([np.mean([bur[a][s] for a in ARMS]) for s in seeds])
    e = np.array([np.mean([euc[a][s] for a in ARMS]) for s in seeds])
    d = b - e

    sw = stats.shapiro(d).pvalue
    if sw >= 0.05:
        t = stats.ttest_rel(b, e); name = f"paired t({len(d)-1})"; stat = t.statistic
    else:
        t = stats.wilcoxon(b, e);  name = "Wilcoxon W";            stat = t.statistic
    ci = stats.t.interval(0.95, len(d)-1, d.mean(), d.std(ddof=1)/np.sqrt(len(d)))

    print(f"\n### {label}   (n = {len(seeds)} parent seeds)")
    for s, bi, ei, di in zip(seeds, b, e, d):
        print(f"    seed {s}:  bures {bi:7.3f}   euclidean {ei:7.3f}   diff {di:+7.3f}")
    print(f"    mean difference  {d.mean():+.2f}   sd {d.std(ddof=1):.2f}")
    print(f"    Shapiro-Wilk p   {sw:.3f}")
    print(f"    {name} = {stat:.2f},  p = {t.pvalue:.5f}")
    print(f"    95% CI           [{ci[0]:.2f}, {ci[1]:.2f}]")
    print(f"    -> suggested wording: \"a difference of {d.mean():.2f} points "
          f"(95% CI [{ci[0]:.2f},{ci[1]:.2f}], n={len(seeds)} parent seeds)\"")

print("\nNote: the per-arm figures already reported (+5.57, +4.50, +4.55 etc.)")
print("are each n=5 and were never pooled -- those need no change.")
