# %% [markdown]
# ## 1. Configuration and inputs

# %%
import os, sys, json, glob, shutil, math, time, gc, importlib
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR
ops = importlib.reload(ops); V = importlib.reload(V); FR = importlib.reload(FR)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 2 seeds, 2-3 epochs: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("generality_out")
SEEDS = [0, 1, 2, 3, 4]
# Each setting: dataset, model width, and whether parents may be trained here if no
# checkpoints are attached. 13x parents take roughly 7x longer per epoch than the anchor
# (about 18 GPU-hours for one 12-layer parent on a T4), so they are only fused from
# uploaded checkpoints unless TRAIN_LARGE is set.
TRAIN_LARGE = False
SETTINGS = [
    dict(name="tin", dataset="tin", width="base", prefix="tin_", epochs_A=60, epochs_B=100, trainable=True),
    dict(name="large", dataset="cifar100", width="large", prefix="L_", epochs_A=60, epochs_B=100,
         trainable=TRAIN_LARGE),
]
BS = 128
if QUICK:
    SEEDS = [0, 1]
    for st in SETTINGS:
        st.update(epochs_A=2, epochs_B=3)
if DRYRUN:
    SEEDS = [0, 1]
    BS = 16
    for st in SETTINGS:
        st.update(epochs_A=1, epochs_B=1)
SUFFIX = "_QUICK" if QUICK else "_DRY" if DRYRUN else ""
CKPT = os.path.join(OUT_DIR, "parents" + SUFFIX)
os.makedirs(CKPT, exist_ok=True)


def ckpt_name(st, cfg, s):
    return f"{st['prefix']}Parent_{cfg}_seed{s}"


# Checkpoints: anything attached under /kaggle/input whose name matches the original
# code's naming ({prefix}Parent_{A|B-12}_seed{s}_best.pth) or this notebook's
# ({prefix}Parent_{A|B-12}_seed{s}.pth) is reused, so the paper's own parents can be fused.
search = [os.environ["MSOT_INPUT_DIR"]] if os.environ.get("MSOT_INPUT_DIR") else ["/kaggle/input"]
for root in search:
    for st in SETTINGS:
        for s in SEEDS:
            for cfg in ("A", "B-12"):
                n = ckpt_name(st, cfg, s)
                if os.path.exists(os.path.join(CKPT, n + ".done")):
                    continue
                hits = (glob.glob(os.path.join(root, "**", n + "_best.pth"), recursive=True) +
                        glob.glob(os.path.join(root, "**", n + ".pth"), recursive=True))
                if hits:
                    shutil.copy(hits[0], os.path.join(CKPT, n + ".pth"))
                    json.dump({"source": hits[0]}, open(os.path.join(CKPT, n + ".done"), "w"))
                    print("reusing", hits[0])
    for f in glob.glob(os.path.join(root, "**", "followup_*" + SUFFIX + ".jsonl"), recursive=True):
        dst = os.path.join(OUT_DIR, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst); print("resuming results from", f)

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable -> switch the accelerator to 'GPU T4 x2'.", e)
N_GPU = torch.cuda.device_count() if DEVICE == "cuda" else 1
ops.SINKHORN_DEVICE = DEVICE
print(f"OUT_DIR={OUT_DIR} device={DEVICE} x{N_GPU} QUICK={QUICK} DRYRUN={DRYRUN} seeds={SEEDS}")

# %% [markdown]
# ## 2. Data and parents (trained here only where no checkpoints were attached)

# %%
DATA, CACHE = {}, {}
for st in SETTINGS:
    if st["dataset"] in DATA:
        continue
    cache = (os.path.join(OUT_DIR, f"synth_{st['dataset']}.pt") if DRYRUN
             else f"/tmp/{st['dataset']}/{st['dataset']}_uint8.pt")
    if DRYRUN:
        V.synthetic_data(cache, st["dataset"], n_train=256, n_test=200)
    elif st["dataset"] == "tin":
        V.prepare_tinyimagenet(cache)
    else:
        V.prepare_cifar100(cache)
    DATA[st["dataset"]], CACHE[st["dataset"]] = V.load_data(cache, st["dataset"]), cache
    print(st["dataset"], "train", tuple(DATA[st["dataset"]]["train_x"].shape),
          "eval", tuple(DATA[st["dataset"]]["test_x"].shape))

jobs = []
for st in SETTINGS:
    for cfg, ep in (("B-12", st["epochs_B"]), ("A", st["epochs_A"])):      # longest first
        for s in SEEDS:
            n = ckpt_name(st, cfg, s)
            done = os.path.join(CKPT, n + ".done")
            if os.path.exists(done):
                continue
            if not st["trainable"]:
                continue
            jobs.append(dict(name=n, done=done, log=os.path.join(CKPT, n + ".log"),
                             args=["--mode", "train", "--config", cfg, "--seed", str(s), "--epochs", str(ep),
                                   "--data", CACHE[st["dataset"]], "--dataset", st["dataset"],
                                   "--width", st["width"], "--bs", str(BS), "--name", n, "--out", CKPT]))
FR.run_jobs(jobs, N_GPU, DEVICE == "cuda", poll=5 if DRYRUN else 120)

PARENTS = {}
for st in SETTINGS:
    for s in SEEDS:
        for cfg in ("A", "B-12"):
            n = ckpt_name(st, cfg, s)
            if not os.path.exists(os.path.join(CKPT, n + ".pth")):
                continue
            m = V.build_vit_parent(cfg, **V.model_overrides(st["dataset"], st["width"]))
            m.load_state_dict(torch.load(os.path.join(CKPT, n + ".pth"), map_location="cpu"))
            PARENTS[(st["name"], cfg, s)] = (m.eval(), V.evaluate(m, DATA[st["dataset"]], DEVICE))
            print(f"{n}: {PARENTS[(st['name'], cfg, s)][1]:.2f}%")
for st in SETTINGS:
    have = sum((st["name"], c, s) in PARENTS for s in SEEDS for c in ("A", "B-12"))
    if have < 2 * len(SEEDS):
        print(f"setting '{st['name']}': {have}/{2 * len(SEEDS)} parents available"
              + ("" if st["trainable"] else " (attach the original checkpoints to include it)"))

# %% [markdown]
# ## 3. Fusion: the re-run's 22 children, same-seed and cross-seed pairs

# %%
SPECS = FR.step_specs()
if DRYRUN:     # keep the CPU test short
    SPECS = {k: v for k, v in SPECS.items() if k in ("naive", "fac_bures_none", "fac_euclidean_none",
             "fac_euclid_matched_none", "tsweep_bures_t0.25", "tsweep_euclidean_t0.25",
             "tsweep_euclid_matched_t0.25", "tsweep_bures_t0.10", "tsweep_euclidean_t0.10",
             "tsweep_euclid_matched_t0.10", "fac_bures_sinkhorn", "fac_euclidean_sinkhorn",
             "fac_euclid_matched_sinkhorn", "fac_bures_hungarian", "fac_euclidean_hungarian",
             "fac_euclid_matched_hungarian", "fac_identity_pad_none", "fac_identity_pad_sinkhorn",
             "fac_identity_pad_hungarian")}


def results_path(st):
    return os.path.join(OUT_DIR, f"followup_{st['name']}{SUFFIX}.jsonl")


for st in SETTINGS:
    for i, s in enumerate(SEEDS):
        for cond, sb in (("same", s), ("cross", SEEDS[(i + 1) % len(SEEDS)])):
            if (st["name"], "A", s) not in PARENTS or (st["name"], "B-12", sb) not in PARENTS:
                continue
            if DRYRUN and st["name"] == "large" and cond == "cross":
                continue
            pid = f"{st['name']}_{cond}_A{s}_B{sb}"
            (A, accA), (B, accB) = PARENTS[(st["name"], "A", s)], PARENTS[(st["name"], "B-12", sb)]
            base = dict(pair=pid, setting=st["name"], condition=cond, seed_A=s, seed_B=sb,
                        acc_A=accA, acc_B=accB, better=max(accA, accB))
            try:
                FR.run_fusion_pair(FR.PairContext(A, B, DATA[st["dataset"]], pid, DEVICE), base,
                                   SPECS, results_path(st), tag=st["name"])
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"!! {pid} failed: {e} -- re-run this cell to retry")

# %% [markdown]
# ## 4. Analysis: does the step-length result hold in each setting?

# %%
def analyze():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    for st in SETTINGS:
        rows = FR.read_log(results_path(st))
        if not rows:
            continue
        T = {(r["pair"], r["method"]): r for r in rows}
        ret = lambda p, m: 100 * T[(p, m)]["acc"] / T[(p, m)]["better"]
        say("=" * 100)
        say(f"SETTING: {st['name']} ({st['dataset']}, width {st['width']}).  Retention = % of the better parent.")
        say("=" * 100)
        for cond in ("same", "cross"):
            ps = sorted({r["pair"] for r in rows if r["condition"] == cond})
            ps = [p for p in ps if all((p, m) in T for m in SPECS)]
            if not ps:
                continue
            accA = np.mean([T[(p, 'naive')]['acc_A'] for p in ps])
            accB = np.mean([T[(p, 'naive')]['acc_B'] for p in ps])
            say(f"\n--- {cond} initialisation ({len(ps)} complete pairs; parents A {accA:.2f}%, B {accB:.2f}%) ---")
            say(f"{'child':<32}{'retention':>16}{'acc':>9}{'disp':>8}")
            for m in SPECS:
                v = [ret(p, m) for p in ps]
                say(f"{m:<32}{np.mean(v):>9.2f} +-{np.std(v, ddof=1) if len(v) > 1 else 0:5.2f}"
                    f"{np.mean([T[(p, m)]['acc'] for p in ps]):>9.2f}{np.mean([T[(p, m)]['rel_disp_from_B'] for p in ps]):>8.3f}")
            v = lambda m: [ret(p, m) for p in ps]
            pooled = lambda syn: [np.mean([ret(p, f"fac_{syn}_{a}") for a in FR.ARMS]) for p in ps]
            FR.print_family(say, f"[{st['name']}/{cond}] interpolation rule and step length", [
                FR.paired(pooled("bures"), pooled("euclidean"), "Bures - Euclidean, t=1/2 (pooled arms)"),
                FR.paired(v("tsweep_bures_t0.10"), v("tsweep_euclidean_t0.10"), "Bures - Euclidean, same t=0.10"),
                FR.paired(v("tsweep_bures_t0.25"), v("tsweep_euclidean_t0.25"), "Bures - Euclidean, same t=0.25"),
                FR.paired(pooled("bures"), pooled("euclid_matched"), "Bures - matched Euclidean, t=1/2 (pooled)"),
                FR.paired(v("tsweep_bures_t0.25"), v("tsweep_euclid_matched_t0.25"), "Bures - matched Euclidean, t=0.25"),
                FR.paired(v("tsweep_bures_t0.10"), v("tsweep_euclid_matched_t0.10"), "Bures - matched Euclidean, t=0.10")])
            FR.print_family(say, f"[{st['name']}/{cond}] alignment", [
                FR.paired(v(f"fac_{syn}_{a}"), v(f"fac_{syn}_none"), f"{syn}: {a} - none")
                for syn in ("bures", "euclidean", "identity_pad") for a in ("sinkhorn", "hungarian")])
            if "macro_proportional" in SPECS:
                FR.print_family(say, f"[{st['name']}/{cond}] baselines", [
                    FR.paired(v("fac_bures_sinkhorn"), v("naive"), "full pipeline - naive averaging"),
                    FR.paired(v("fac_bures_none"), v("macro_proportional"), "FGW - proportional (Bures, none)")])
            # a single global Euclidean weight at the Bures t=1/4 displacement (interpolated from the sweep)
            g = [FR.interp_at([(T[(p, m)]["rel_disp_from_B"], ret(p, m)) for m in
                               ("tsweep_euclidean_t0.10", "tsweep_euclidean_t0.25", "fac_euclidean_none")],
                              T[(p, "tsweep_bures_t0.25")]["rel_disp_from_B"]) for p in ps]
            rho = np.mean([T[(p, 'fac_bures_none')]['rel_disp_from_B'] / T[(p, 'fac_euclidean_none')]['rel_disp_from_B']
                           for p in ps])
            say(f"  global Euclidean weight at the Bures t=1/4 displacement (interpolated): {np.mean(g):.1f}% vs Bures "
                f"{np.mean(v('tsweep_bures_t0.25')):.1f}%;  displacement ratio Bures/Euclidean at t=1/2: {rho:.2f}")
    open(os.path.join(OUT_DIR, f"followup_generality{SUFFIX}_report.txt"), "w").write("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        panels = []
        for st in SETTINGS:
            rows = FR.read_log(results_path(st))
            T = {(r["pair"], r["method"]): r for r in rows}
            for cond in ("same", "cross"):
                ps = [p for p in sorted({r["pair"] for r in rows if r["condition"] == cond})
                      if all((p, m) in T for m in SPECS)]
                if ps:
                    panels.append((f"{st['name']}, {cond} init. (n={len(ps)})", T, ps))
        if panels:
            fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.6), dpi=150, sharey=True,
                                     squeeze=False)
            for ax, (title, T, ps) in zip(axes[0], panels):
                for syn, col, lab, mk in (("euclidean", "#8c8c8c", "Euclidean", "o"), ("bures", "#2a6fdb", "Bures", "o"),
                                          ("euclid_matched", "#c46f1a", "Euclidean, matched step", "s")):
                    ms = [f"tsweep_{syn}_t0.10", f"tsweep_{syn}_t0.25", f"fac_{syn}_none"]
                    xs = [np.mean([T[(p, m)]["rel_disp_from_B"] for p in ps]) for m in ms]
                    ys = [np.mean([100 * T[(p, m)]["acc"] / T[(p, m)]["better"] for p in ps]) for m in ms]
                    ax.plot(xs, ys, marker=mk, color=col, label=lab, lw=1.5, ms=4,
                            ls="--" if syn == "euclid_matched" else "-")
                ax.set_title(title, fontsize=8); ax.set_xlabel("weight change from Parent B", fontsize=8)
                ax.spines[["top", "right"]].set_visible(False)
            axes[0][0].set_ylabel("zero-shot retention (%)"); axes[0][0].legend(frameon=False, fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT_DIR, f"followup_generality{SUFFIX}_figure.png")); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("saved", os.path.join(OUT_DIR, f"followup_generality{SUFFIX}_report.txt"))


analyze()
