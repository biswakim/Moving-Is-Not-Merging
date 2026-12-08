# %% [markdown]
# ## 1. Configuration

# %%
import os, sys, json, gc, time, glob, shutil, math, queue, threading, subprocess, importlib
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops
import vit_lib as V
ops = importlib.reload(ops); V = importlib.reload(V)     # pick up re-written files without a restart

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 2 seeds, 2-3 epochs: checks the plumbing (~10 min)
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("vit_out")
CFG = dict(
    seeds=[0, 1, 2, 3, 4],                 # 5 parent seeds, as in the paper's mechanism grid
    config_A="A", config_B="B-12", epochs_A=60, epochs_B=100,   # the paper's 6L vs 12L anchor
    train_bs=128,                          # paper: 128
    alpha=0.4, beta=0.5, eps_fgw=0.02, eps_sink=0.02, n_calib=32,
    data_cache="/tmp/cifar100/cifar100_uint8.pt",
    ckpt_dir=os.path.join(OUT_DIR, "vit_parents"),
    results_path=os.path.join(OUT_DIR, "msot_vit_results.jsonl"),
)
if QUICK:
    CFG.update(seeds=[0, 1], epochs_A=2, epochs_B=3,
               ckpt_dir=os.path.join(OUT_DIR, "vit_parents_QUICK"),
               results_path=os.path.join(OUT_DIR, "msot_vit_QUICK.jsonl"))
if DRYRUN:
    CFG.update(seeds=[0, 1], epochs_A=1, epochs_B=1, data_cache=os.path.join(OUT_DIR, "synth.pt"), train_bs=16,
               ckpt_dir=os.path.join(OUT_DIR, "vit_parents_DRY"),
               results_path=os.path.join(OUT_DIR, "msot_vit_DRYRUN.jsonl"))
os.makedirs(CFG["ckpt_dir"], exist_ok=True)

# Resume in a new session: attach the previous version's output as input data.
if os.path.isdir("/kaggle/input"):
    for f in glob.glob("/kaggle/input/**/" + os.path.basename(CFG["results_path"]), recursive=True)[:1]:
        if not os.path.exists(CFG["results_path"]):
            shutil.copy(f, CFG["results_path"]); print("resuming results from", f)
    for f in glob.glob("/kaggle/input/**/Parent_*_seed*.done", recursive=True):
        stem = f[:-5]
        dst = os.path.join(CFG["ckpt_dir"], os.path.basename(stem))
        if os.path.exists(stem + ".pth") and not os.path.exists(dst + ".done"):
            shutil.copy(stem + ".pth", dst + ".pth"); shutil.copy(f, dst + ".done")
            print("reusing parent checkpoint", os.path.basename(stem))

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable (P100 with a new PyTorch?) -> switch to 'GPU T4 x2'.", e)
N_GPU = torch.cuda.device_count() if DEVICE == "cuda" else 1
ops.SINKHORN_DEVICE = DEVICE
print(f"OUT_DIR={OUT_DIR}  device={DEVICE} x{N_GPU}  QUICK={QUICK}  DRYRUN={DRYRUN}  seeds={CFG['seeds']}")

# %% [markdown]
# ## 2. Data and the initialisation check
#
# Under the paper's protocol the seed is set right before each model is built, so a same-seed
# Parent A and Parent B start from identical embeddings and identical first six blocks.

# %%
if DRYRUN:
    V.synthetic_cifar(CFG["data_cache"])
else:
    V.prepare_cifar100(CFG["data_cache"])
DATA = V.load_cifar(CFG["data_cache"])
print("train", tuple(DATA["train_x"].shape), "test", tuple(DATA["test_x"].shape))

s0, s1 = CFG["seeds"][0], CFG["seeds"][1]
INIT_SAME = V.init_sharing(CFG["config_A"], s0, CFG["config_B"], s0)
INIT_CROSS = V.init_sharing(CFG["config_A"], s0, CFG["config_B"], s1)
print(f"Parent A parameters bit-identical to Parent B's at init: same seed {100 * INIT_SAME:.1f}%, "
      f"different seeds {100 * INIT_CROSS:.1f}%")

# %% [markdown]
# ## 3. Train the parents (one subprocess per parent, one queue per GPU; resumable)

# %%
def parent_name(cfg, seed):
    return f"Parent_{cfg}_seed{seed}"


def parent_done(cfg, seed):
    return os.path.exists(os.path.join(CFG["ckpt_dir"], parent_name(cfg, seed) + ".done"))


def train_all_parents():
    jobs = [(CFG["config_B"], s, CFG["epochs_B"]) for s in CFG["seeds"]] + \
           [(CFG["config_A"], s, CFG["epochs_A"]) for s in CFG["seeds"]]      # longest first
    jobs = [j for j in jobs if not parent_done(j[0], j[1])]
    if not jobs:
        print("all parents trained (cached)"); return
    print(f"training {len(jobs)} parents on {N_GPU} worker(s)")
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    logs = {}

    def worker(gpu):
        while True:
            try:
                cfg, seed, ep = q.get_nowait()
            except queue.Empty:
                return
            name = parent_name(cfg, seed)
            logs[gpu] = os.path.join(CFG["ckpt_dir"], name + ".log")
            env = dict(os.environ)
            if DEVICE == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            with open(logs[gpu], "w") as lf:
                subprocess.run([sys.executable, "vit_train.py", "--config", cfg, "--seed", str(seed),
                                "--epochs", str(ep), "--data", CFG["data_cache"], "--out", CFG["ckpt_dir"],
                                "--bs", str(CFG["train_bs"])],
                               env=env, stdout=lf, stderr=subprocess.STDOUT)

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(N_GPU)]
    for t in threads:
        t.start()
    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(5 if DRYRUN else 120)
        status = []
        for g, lp in sorted(logs.items()):
            try:
                last = [l for l in open(lp).read().splitlines() if l.strip()][-1]
            except Exception:
                last = "..."
            status.append(f"[w{g}] {os.path.basename(lp)[:-4]}: {last}")
        print(f"{(time.time() - t0) / 60:5.1f} min | " + " | ".join(status), flush=True)
    for cfg, seed, _ in jobs:
        if not parent_done(cfg, seed):
            lp = os.path.join(CFG["ckpt_dir"], parent_name(cfg, seed) + ".log")
            print(f"!! {parent_name(cfg, seed)} did not finish. Log tail:\n" +
                  "\n".join(open(lp).read().splitlines()[-15:]))


train_all_parents()


def load_parent(cfg, seed):
    m = V.build_vit_parent(cfg)
    m.load_state_dict(torch.load(os.path.join(CFG["ckpt_dir"], parent_name(cfg, seed) + ".pth"),
                                 map_location="cpu"))
    return m.eval()


PARENTS = {}
for s in CFG["seeds"]:
    for cfg in (CFG["config_A"], CFG["config_B"]):
        if parent_done(cfg, s):
            m = load_parent(cfg, s)
            acc, preds = V.evaluate(m, DATA, DEVICE, return_preds=True)
            PARENTS[(cfg, s)] = (m, acc, preds)
            print(f"{parent_name(cfg, s):<22} test acc {acc:.2f}%")

# %% [markdown]
# ## 4. Fusion: same-seed pairs (paper protocol) vs cross-seed pairs (independent), same parents

# %%
ARMS = list(ops.ALIGNMENT_ARMS)


def method_specs():
    s = {"naive": dict(kind="naive")}
    for syn in ["bures", "euclidean", "identity_pad"]:
        for ali in ARMS:
            s[f"fac_{syn}_{ali}"] = dict(synthesis=syn, alignment=ali)
    for ali in ARMS:
        s[f"fac_euclid_matched_{ali}"] = dict(synthesis="euclid_matched", alignment=ali)
    for syn in ["bures", "euclidean", "euclid_matched"]:
        for t in (0.1, 0.25):
            s[f"tsweep_{syn}_t{t:.2f}"] = dict(synthesis=syn, alignment="none", micro_lam=1 - t)
    s["resal_bures_none"] = dict(synthesis="bures", alignment="none", resal=True)
    s["resal_euclidean_hungarian"] = dict(synthesis="euclidean", alignment="hungarian", resal=True)
    s["macro_proportional"] = dict(synthesis="bures", alignment="none", plan="proportional")
    return s


def pair_list():
    K = CFG["seeds"]
    out = []
    for i, s in enumerate(K):
        out.append(("same", s, s))
        out.append(("cross", s, K[(i + 1) % len(K)]))
    return out


def read_log():
    rows = []
    if os.path.exists(CFG["results_path"]):
        for line in open(CFG["results_path"]):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def log_row(row):
    with open(CFG["results_path"], "a+b") as f:
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row) + "\n").encode())


def calib_batch(pair_id):
    import zlib
    g = torch.Generator().manual_seed(zlib.crc32(pair_id.encode()))
    idx = torch.randperm(DATA["train_x"].shape[0], generator=g)[:CFG["n_calib"]]
    return DATA["train_x"][idx]


def run_pair(cond, sa, sb):
    pid = f"{cond}_A{sa}_B{sb}"
    if (CFG["config_A"], sa) not in PARENTS or (CFG["config_B"], sb) not in PARENTS:
        print(f"[{pid}] parents missing -- skipped"); return
    done = {r["method"] for r in read_log() if r.get("pair") == pid}
    specs = method_specs()
    todo = [m for m in specs if m not in done]
    if not todo:
        print(f"[{pid}] complete (cached)"); return
    A, accA, predA = PARENTS[(CFG["config_A"], sa)]
    B, accB, predB = PARENTS[(CFG["config_B"], sb)]
    nhead = B.blocks[0].attn.num_heads
    calib = calib_batch(pid)
    blocks_A = [V.extract_block(b) for b in A.blocks]
    blocks_B = [V.extract_block(b) for b in B.blocks]
    # residual-stream correspondence (how far A's and B's coordinate systems agree)
    perm, rstats = ops.residual_permutation(V.residual_features(A, calib, DEVICE),
                                            V.residual_features(B, calib, DEVICE))
    rstats["patch_embed_cos"] = float(torch.nn.functional.cosine_similarity(
        A.patch_embed.weight.flatten(), B.patch_embed.weight.flatten(), dim=0))
    base = dict(pair=pid, condition=cond, seed_A=sa, seed_B=sb, acc_A=accA, acc_B=accB,
                better=max(accA, accB), init_shared=V.init_sharing(CFG["config_A"], sa, CFG["config_B"], sb),
                **rstats)
    if "parents" not in done:
        chk = ops.invariance_checks(blocks_B[0], blocks_A[0], nhead)
        log_row({**base, "method": "parents", **chk})
    print(f"[{pid}] A={accA:.2f}% B={accB:.2f}%  init shared {100 * base['init_shared']:.0f}%  "
          f"residual corr identity-order {rstats['res_corr_identity_mean']:.3f}, "
          f"matched {rstats['res_corr_mean']:.3f}  patch_embed cos {rstats['patch_embed_cos']:.3f}")
    M, C1, C2 = ops.build_graph_costs(V.block_features(A, calib, DEVICE), V.block_features(B, calib, DEVICE),
                                      beta=CFG["beta"])
    T_fgw, solver = ops.fgw_plan(M, C1, C2, alpha=CFG["alpha"], epsilon=CFG["eps_fgw"])
    plans = {"fgw": (T_fgw, solver), "proportional": (ops.proportional_plan(len(A.blocks), len(B.blocks)), "nw")}
    blocks_A_res = None
    for meth in todo:
        sp = specs[meth]
        t0 = time.time()
        extra = {}
        if sp.get("kind") == "naive":
            child = V.naive_average(A, B)
        else:
            T, solv = plans[sp.get("plan", "fgw")]
            slots = ops.compute_interpolation_weights(T)
            src = blocks_A
            if sp.get("resal"):
                if blocks_A_res is None:
                    blocks_A_res = [V.extract_block(b) for b in V.permute_residual(A, perm).blocks]
                src = blocks_A_res
            child, info = V.msot_fuse(B, src, blocks_B, slots, nhead, sp["synthesis"], sp["alignment"],
                                      CFG["eps_sink"], micro_lam=sp.get("micro_lam", 0.5))
            extra = dict(info, plan=sp.get("plan", "fgw"), solver=solv, synthesis=sp["synthesis"],
                         alignment=sp["alignment"], t=round(1 - sp.get("micro_lam", 0.5), 2))
        acc, pc = V.evaluate(child, DATA, DEVICE, return_preds=True)
        row = {**base, "method": meth, "acc": acc, **extra,
               "agree_B": float((pc == predB).float().mean()), "agree_A": float((pc == predA).float().mean()),
               "rel_disp_from_B": V.relative_displacement(child, B), "seconds": round(time.time() - t0, 1)}
        log_row(row)
        print(f"[{pid}] {meth:<28} acc={acc:6.2f}%  ret={100 * acc / base['better']:6.1f}%  "
              f"agreeB={row['agree_B']:.3f}  disp={row['rel_disp_from_B']:.3f}")
        del child
        gc.collect()


for cond, sa, sb in pair_list():
    try:
        run_pair(cond, sa, sb)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"!! pair {cond} A{sa} B{sb} failed: {e} -- re-run this cell to retry")

# %% [markdown]
# ## 5. Analysis (unit = parent pair within a condition; between conditions, paired by Parent A's seed)

# %%
from scipy import stats as sps


def paired(a, b, label):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    r = dict(label=label, n=n, diff=d.mean() if n else np.nan, lo=np.nan, hi=np.nan, p=np.nan,
             test="--", wins=int((d > 0).sum()))
    if n < 3 or d.std(ddof=1) == 0:
        return r
    half = sps.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    normal = sps.shapiro(d).pvalue > 0.05
    p = sps.ttest_rel(a, b).pvalue if normal else sps.wilcoxon(a, b).pvalue
    r.update(lo=d.mean() - half, hi=d.mean() + half, p=float(p), test="t" if normal else "Wilcoxon")
    return r


def holm(rows):
    idx = sorted([i for i, r in enumerate(rows) if not np.isnan(r["p"])], key=lambda i: rows[i]["p"])
    run = 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - k) * rows[i]["p"]))
        rows[i]["p_holm"] = run
    for r in rows:
        r.setdefault("p_holm", np.nan)
    return rows


def analyze():
    rows = read_log()
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    T = {(r["pair"], r["method"]): r for r in rows}
    ret = lambda p, m: 100 * T[(p, m)]["acc"] / T[(p, m)]["better"]
    pairs = {c: sorted({r["pair"] for r in rows if r["condition"] == c}) for c in ("same", "cross")}
    if not rows:
        say("no results yet"); return
    say("=" * 96)
    say(f"MSOT on CIFAR-100 ViTs (6L vs 12L): same-seed vs cross-seed parent pairs")
    say("=" * 96)
    say(f"Init: Parent A params bit-identical to Parent B's at initialisation -- same seed "
        f"{100 * INIT_SAME:.1f}%, different seeds {100 * INIT_CROSS:.1f}%")
    say("\nParents (test accuracy %)")
    for (cfg, s), (_, acc, _) in sorted(PARENTS.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        say(f"  {parent_name(cfg, s):<22} {acc:.2f}")
    say("\nResidual-stream agreement between A and B (mean over pairs)")
    for c in ("same", "cross"):
        ps = pairs[c]
        if ps:
            g = lambda k: np.mean([T[(p, 'parents')][k] for p in ps if (p, 'parents') in T])
            say(f"  {c:<6} corr in original order {g('res_corr_identity_mean'):.3f} | after matching "
                f"{g('res_corr_mean'):.3f} | patch_embed cosine {g('patch_embed_cos'):.3f}")
    order = [m for m in method_specs()]
    say("\nZero-shot retention (% of better parent), mean +- sd over pairs")
    say(f"{'method':<30}" + "".join(f"{c + ' ret':>16}{c + ' acc':>11}{c + ' disp':>11}" for c in ("same", "cross")))
    for m in order:
        cells = ""
        for c in ("same", "cross"):
            ps = [p for p in pairs[c] if (p, m) in T]
            if not ps:
                cells += f"{'--':>16}{'':>11}{'':>11}"; continue
            v = [ret(p, m) for p in ps]
            cells += (f"{np.mean(v):9.2f} +-{np.std(v, ddof=1) if len(v) > 1 else 0:5.2f}"
                      f"{np.mean([T[(p, m)]['acc'] for p in ps]):11.2f}"
                      f"{np.mean([T[(p, m)]['rel_disp_from_B'] for p in ps]):11.3f}")
        say(f"{m:<30}{cells}")

    all_rows = []

    def family(name, fam):
        holm(fam)
        say(f"\n  {name}  (Holm within family)")
        say(f"  {'comparison':<58}{'n':>3}{'diff':>8}{'95% CI':>18}{'wins':>6}{'test':>9}{'p':>9}{'p_holm':>9}")
        for r in fam:
            ci = f"[{r['lo']:.2f}, {r['hi']:.2f}]" if not np.isnan(r["lo"]) else "--"
            say(f"  {r['label']:<58}{r['n']:>3}{r['diff']:>8.2f}{ci:>18}{r['wins']:>4}/{r['n']}{r['test']:>9}"
                f"{r['p']:>9.2g}{r['p_holm']:>9.2g}")
            all_rows.append({"family": name, **r})

    for c in ("same", "cross"):
        ps = [p for p in pairs[c] if all((p, m) in T for m in order)]
        if len(ps) < 1:
            continue
        say(f"\n--- condition: {c} ({len(ps)} pairs) ---")
        pooled = lambda syn: [np.mean([ret(p, f"fac_{syn}_{a}") for a in ARMS]) for p in ps]
        v = lambda m: [ret(p, m) for p in ps]
        family(f"[{c}] Interpolation rule at t=1/2", [
            paired(pooled("bures"), pooled("euclidean"), "Bures - Euclidean (pooled over arms)"),
            *[paired(v(f"fac_bures_{a}"), v(f"fac_euclidean_{a}"), f"Bures - Euclidean ({a})") for a in ARMS]])
        family(f"[{c}] Same step vs same distance", [
            paired(v("tsweep_bures_t0.10"), v("tsweep_euclidean_t0.10"), "t=0.10: Bures - Euclidean (same t)"),
            paired(v("tsweep_bures_t0.25"), v("tsweep_euclidean_t0.25"), "t=0.25: Bures - Euclidean (same t)"),
            paired(v("tsweep_bures_t0.10"), v("tsweep_euclid_matched_t0.10"), "t=0.10: Bures - matched Euclidean (same distance)"),
            paired(v("tsweep_bures_t0.25"), v("tsweep_euclid_matched_t0.25"), "t=0.25: Bures - matched Euclidean (same distance)"),
            paired(pooled("bures"), pooled("euclid_matched"), "t=0.50: Bures - matched Euclidean (pooled arms)")])
        family(f"[{c}] Alignment mechanism", [
            paired(v(f"fac_{syn}_{a}"), v(f"fac_{syn}_none"), f"{syn}: {a} - none")
            for syn in ("bures", "euclidean", "identity_pad") for a in ("sinkhorn", "hungarian")])
        family(f"[{c}] Baselines and diagnostics", [
            paired(v("fac_bures_sinkhorn"), v("naive"), "full pipeline - naive averaging"),
            paired(v("fac_bures_sinkhorn"), [100 * T[(p, 'naive')]['acc_B'] / T[(p, 'naive')]['better'] for p in ps],
                   "full pipeline - Parent B"),
            paired(v("fac_bures_sinkhorn"), v("macro_proportional"), "full pipeline - reduced (proportional, no align)"),
            paired(v("resal_bures_none"), v("fac_bures_none"), "Bures/none: residual-aligned - not")])

    # between conditions: pair same_A{s}_B{s} with cross_A{s}_B{s+1} by Parent A's seed
    sp = {T[(p, "naive")]["seed_A"]: p for p in pairs["same"] if (p, "naive") in T}
    cp = {T[(p, "naive")]["seed_A"]: p for p in pairs["cross"] if (p, "naive") in T}
    common = sorted(set(sp) & set(cp))
    if common:
        say(f"\n--- same-seed minus cross-seed (paired by Parent A, n={len(common)}) ---")
        family("Effect of shared initialisation", [
            paired([ret(sp[s], m) for s in common], [ret(cp[s], m) for s in common], f"{m}: same - cross")
            for m in ("fac_bures_sinkhorn", "fac_bures_none", "fac_euclidean_hungarian", "naive",
                      "tsweep_bures_t0.25", "tsweep_euclid_matched_t0.25")])

    stem = os.path.splitext(CFG["results_path"])[0]
    with open(stem + "_report.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    import csv
    if all_rows:
        with open(stem + "_tests.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in all_rows for k in r}))
            w.writeheader(); w.writerows(all_rows)
    try:
        plot(stem + "_figure.png", T, pairs, ret)
    except Exception as e:
        print("figure skipped:", e)
    print(f"\nsaved {stem}_report.txt, _tests.csv, _figure.png")


def plot(fname, T, pairs, ret):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150, sharey=True)
    for ax, c in zip(axes, ("same", "cross")):
        ps = pairs[c]
        for syn, col, lab in (("bures", "#2a6fdb", "Bures"), ("euclidean", "#9a9a9a", "Euclidean"),
                              ("euclid_matched", "#333333", "Euclidean, matched to Bures' step")):
            ms = [f"tsweep_{syn}_t0.10", f"tsweep_{syn}_t0.25", f"fac_{syn}_none"]
            if not all((p, m) in T for p in ps for m in ms) or not ps:
                continue
            xs = [np.mean([T[(p, m)]["rel_disp_from_B"] for p in ps]) for m in ms]
            ys = [np.mean([ret(p, m) for p in ps]) for m in ms]
            ax.plot(xs, ys, "o-" if syn != "euclid_matched" else "s--", color=col, label=lab, lw=2, ms=5)
        ax.set_title(f"{'same-seed (paper protocol)' if c == 'same' else 'cross-seed (independent)'} pairs")
        ax.set_xlabel("relative weight change from Parent B")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("zero-shot retention (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)


analyze()
