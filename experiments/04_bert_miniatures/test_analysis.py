"""Known-answer test for analyze(): plant effects in a fake JSONL, recover them."""
import os, sys, json, numpy as np
os.environ["MSOT_DRYRUN"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_experiment.py")).read()
exec(src[:src.index("# %% [markdown]\n# ## 4.")] + src[src.index("# %% [markdown]\n# ## 5."):src.rindex("_ = analyze()")])
from scipy import stats as sps

rng = np.random.default_rng(1)
path = os.path.join(OUT_DIR, "fake.jsonl"); open(path, "w").close()
planted = {"bures": 80.0, "euclidean": 10.0, "identity_pad": 75.0, "euclid_matched": 40.0}
store = {}
for H in [128, 256, 512, 768]:
    for La, Lb in [(4, 6), (8, 12), (2, 10)]:
        pid = f"H{H}_L{La}vsL{Lb}"; better = 0.5
        base = dict(pair=pid, H=H, La=La, Lb=Lb, acc_A=0.45, acc_B=0.5, better=better,
                    n_params_A=1, n_params_B=1, data="fake")
        pe = rng.normal(0, 3)                       # shared pair effect
        rows = [dict(base, method="parent_A", acc=0.45), dict(base, method="parent_B", acc=0.5),
                dict(base, method="naive", acc=better * (5 + rng.normal(0, 1)) / 100)]
        for syn, mu in planted.items():
            for a in ARMS:
                r = mu + pe + rng.normal(0, 1.5) + (2.0 if (syn == "euclidean" and a == "hungarian") else 0)
                store[(pid, syn, a)] = r
                rows.append(dict(base, method=f"fac_{syn}_{a}", acc=better * r / 100))
        for m in ["macro_proportional", "macro_fgw_a0", "macro_fgw_a1"]:
            rows.append(dict(base, method=m, acc=better * (80 + pe + rng.normal(0, 1.5)) / 100))
        rows.append(dict(base, method="tier0", row_perm_rel_err=1e-15, feature_Q_two_sided_rel_err=1e-15,
                         feature_Q_one_sided_rel_change=.1, sinkhorn_mix_rel_change=.1,
                         hung_vs_none_bures_matrices_maxdiff=1e-16, hung_vs_none_open_channels_maxdiff=.1,
                         hung_vs_none_euclid_matrices_maxdiff=.1))
        for r in rows: log_row(r, path)

fams = analyze(path)
pids = sorted({k[0] for k in store}, key=lambda p: (int(p[1:].split("_")[0]), p))
pb = [np.mean([store[(p, "bures", a)] for a in ARMS]) for p in pids]
pe_ = [np.mean([store[(p, "euclidean", a)] for a in ARMS]) for p in pids]
got = fams["Interpolation rule"][0]
assert abs(got["diff"] - (np.mean(pb) - np.mean(pe_))) < 1e-9, got
assert abs(got["diff"] - 70) < 3, got["diff"]
exp_p = sps.ttest_rel(pb, pe_).pvalue if sps.shapiro(np.subtract(pb, pe_)).pvalue > .05 else sps.wilcoxon(pb, pe_).pvalue
assert abs(got["p"] - exp_p) < 1e-12
m = fams["Controls and baselines"][0]; assert abs(m["diff"] - 40) < 3, m
eh = [r for r in fams["Alignment mechanism"] if r["label"] == "euclidean: hungarian - none"][0]
assert abs(eh["diff"] - 2.0) < 1.5, eh
assert all(r["p_holm"] >= r["p"] - 1e-15 for f in fams.values() for r in f if not np.isnan(r["p"]))
print("\nANALYSIS KNOWN-ANSWER TEST PASSED")
