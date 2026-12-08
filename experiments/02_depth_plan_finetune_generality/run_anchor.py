# %% [markdown]
# ## 1. Configuration and inputs

# %%
import os, sys, json, glob, shutil, math, time, gc, importlib, zlib
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR
ops = importlib.reload(ops); V = importlib.reload(V); FR = importlib.reload(FR)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 2 seeds, 2 fine-tuning epochs: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("anchor_out")
CFG = dict(
    seeds=[0, 1, 2, 3, 4],
    ft_epochs=15, ft_lr=3e-4,                 # the paper's fine-tuning budget
    ft_condition="cross",                     # fine-tune independent pairs (set "both" for both conditions)
    plans=["fgw", "fgw_exact", "fgw_hard", "fgw_rowperm", "proportional", "prop_split"],
    plan_ts=[0.4, 0.5, 0.6],
    data_cache="/tmp/cifar100/cifar100_uint8.pt", bs=128,
    ckpt_dir=os.path.join(OUT_DIR, "vit_parents"),
    plans_path=os.path.join(OUT_DIR, "followup_depthplans.jsonl"),
    ft_dir=os.path.join(OUT_DIR, "finetune"),
)
if QUICK:
    CFG.update(seeds=[0, 1], ft_epochs=2, plans_path=os.path.join(OUT_DIR, "followup_depthplans_QUICK.jsonl"),
               ft_dir=os.path.join(OUT_DIR, "finetune_QUICK"))
if DRYRUN:
    CFG.update(seeds=[0, 1], ft_epochs=1, bs=16, plan_ts=[0.5, 0.6],
               data_cache=os.path.join(OUT_DIR, "synth.pt"),
               plans_path=os.path.join(OUT_DIR, "followup_depthplans_DRY.jsonl"),
               ft_dir=os.path.join(OUT_DIR, "finetune_DRY"))
for d in (CFG["ckpt_dir"], CFG["ft_dir"]):
    os.makedirs(d, exist_ok=True)

# Parent checkpoints: the 10 parents of the earlier re-run. Attach that run's output
# (the version with vit_parents/) as input data; they are copied here.
search = [os.environ["MSOT_CKPT_DIR"]] if os.environ.get("MSOT_CKPT_DIR") else ["/kaggle/input"]
import zipfile
for root in search:
    for f in glob.glob(os.path.join(root, "**", "Parent_*_seed*.pth"), recursive=True):
        dst = os.path.join(CFG["ckpt_dir"], os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst)
    # an uploaded results zip that Kaggle did not unpack
    for z in glob.glob(os.path.join(root, "**", "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    b = os.path.basename(n)
                    if b.startswith("Parent_") and b.endswith(".pth") and \
                            not os.path.exists(os.path.join(CFG["ckpt_dir"], b)):
                        with zf.open(n) as src, open(os.path.join(CFG["ckpt_dir"], b), "wb") as dst:
                            shutil.copyfileobj(src, dst)
        except zipfile.BadZipFile:
            pass
missing = [f"Parent_{c}_seed{s}" for s in CFG["seeds"] for c in ("A", "B-12")
           if not os.path.exists(os.path.join(CFG["ckpt_dir"], f"Parent_{c}_seed{s}.pth"))]
if missing:
    print("Files visible under /kaggle/input (first 40):")
    for i, f in enumerate(sorted(glob.glob("/kaggle/input/**/*", recursive=True))):
        if i >= 40:
            break
        print("  ", f)
    raise SystemExit("Missing parent checkpoints: " + ", ".join(missing) +
                     "\nAttach the earlier ViT run's checkpoints via 'Add Input': either that notebook's saved "
                     "output (Your Work), or the downloaded results zip uploaded as a new Dataset.")

# Resume: earlier outputs of THIS notebook, if attached
if os.path.isdir("/kaggle/input"):
    for f in glob.glob("/kaggle/input/**/" + os.path.basename(CFG["plans_path"]), recursive=True)[:1]:
        if not os.path.exists(CFG["plans_path"]):
            shutil.copy(f, CFG["plans_path"]); print("resuming depth-plan results from", f)
    for f in glob.glob(f"/kaggle/input/**/{os.path.basename(CFG['ft_dir'])}/*.done", recursive=True):
        if not os.path.exists(os.path.join(CFG["ft_dir"], os.path.basename(f))):
            shutil.copy(f, CFG["ft_dir"])

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable -> switch the accelerator to 'GPU T4 x2'.", e)
N_GPU = torch.cuda.device_count() if DEVICE == "cuda" else 1
ops.SINKHORN_DEVICE = DEVICE
print(f"OUT_DIR={OUT_DIR} device={DEVICE} x{N_GPU} QUICK={QUICK} DRYRUN={DRYRUN} seeds={CFG['seeds']}")

# %%
if DRYRUN:
    V.synthetic_data(CFG["data_cache"], "cifar100", n_train=256, n_test=200)
else:
    V.prepare_cifar100(CFG["data_cache"])
DATA = V.load_data(CFG["data_cache"], "cifar100")

PARENTS = {}
for s in CFG["seeds"]:
    for c in ("A", "B-12"):
        m = V.build_vit_parent(c)
        m.load_state_dict(torch.load(os.path.join(CFG["ckpt_dir"], f"Parent_{c}_seed{s}.pth"), map_location="cpu"))
        PARENTS[(c, s)] = (m.eval(), V.evaluate(m, DATA, DEVICE))
        print(f"Parent_{c}_seed{s}: {PARENTS[(c, s)][1]:.2f}%")


def pairs(condition):
    K = CFG["seeds"]
    out = []
    for i, s in enumerate(K):
        if condition in ("same", "both"):
            out.append(("same", s, s))
        if condition in ("cross", "both"):
            out.append(("cross", s, K[(i + 1) % len(K)]))
    return out

# %% [markdown]
# ## 2. Experiment 2: what is it about the FGW plan?
#
# In the re-run the FGW plan beat proportional slot assignment by about 5 points. The FGW
# plan splits nearly every slot (each child block is synthesised from two Parent-A blocks),
# proportional assignment of 6 onto 12 splits none, and the FGW children also moved slightly
# less. Six plans separate these factors:
#
# | plan | correspondence | splits |
# |---|---|---|
# | `fgw` | FGW (entropic) | ~all slots |
# | `fgw_exact` | FGW (exact solver) | fewer |
# | `fgw_hard` | FGW, top block per slot | none |
# | `fgw_rowperm` | FGW mass profile, Parent-A blocks relabelled at random | same as `fgw` |
# | `proportional` | depth-proportional | none |
# | `prop_split` | depth-proportional, linear blend of neighbours | ~all slots |
#
# Each plan is run with Bures at t = 0.4, 0.5, 0.6 (so plans can be compared at **equal
# displacement**) and with matched-step Euclidean at t = 0.5.

# %%
def plan_specs():
    s = {}
    for p in CFG["plans"]:
        for t in CFG["plan_ts"]:
            s[f"plan_{p}_bures_t{t:.2f}"] = dict(synthesis="bures", alignment="none", plan=p, micro_lam=1 - t)
        s[f"plan_{p}_matched_t0.50"] = dict(synthesis="euclid_matched", alignment="none", plan=p)
    return s


for cond, sa, sb in pairs("both"):
    pid = f"{cond}_A{sa}_B{sb}"
    (A, accA), (B, accB) = PARENTS[("A", sa)], PARENTS[("B-12", sb)]
    base = dict(pair=pid, condition=cond, seed_A=sa, seed_B=sb, acc_A=accA, acc_B=accB, better=max(accA, accB))
    try:
        FR.run_fusion_pair(FR.PairContext(A, B, DATA, pid, DEVICE), base, plan_specs(), CFG["plans_path"],
                           tag="depth plans")
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"!! {pid} failed: {e} -- re-run this cell to retry")

# %% [markdown]
# ## 3. Experiment 3: is there a fine-tuning payoff?
#
# Each child below is fine-tuned for the paper's 15-epoch budget with the **same data order
# and augmentation** (one seed per pair), evaluated after every epoch. The key control is
# **Parent B fine-tuned for the same budget**: a fused child is only useful if it beats
# spending that compute on Parent B alone.

# %%
FT_CHILDREN = {
    "naive": dict(kind="naive"),
    "full_t0.50": dict(synthesis="bures", alignment="sinkhorn"),               # the full pipeline
    "bures_t0.25": dict(synthesis="bures", alignment="none", micro_lam=0.75),
    "matched_t0.25": dict(synthesis="euclid_matched", alignment="none", micro_lam=0.75),
    "parentB": dict(kind="parentB"),
}
jobs = []
for cond, sa, sb in pairs(CFG["ft_condition"]):
    pid = f"{cond}_A{sa}_B{sb}"
    (A, accA), (B, accB) = PARENTS[("A", sa)], PARENTS[("B-12", sb)]
    ctx = None
    for name, sp in FT_CHILDREN.items():
        tag = f"{pid}__{name}"
        init = os.path.join(CFG["ft_dir"], tag + ".pth")
        done = os.path.join(CFG["ft_dir"], tag + ".done")
        if not os.path.exists(done) and not os.path.exists(init):
            if sp.get("kind") == "parentB":
                child = B
            else:
                ctx = ctx or FR.PairContext(A, B, DATA, pid, DEVICE)
                child, _ = ctx.build(sp)
            torch.save(child.state_dict(), init)
        jobs.append(dict(name=tag, done=done, log=os.path.join(CFG["ft_dir"], tag + ".log"),
                         args=["--mode", "finetune", "--config", "B-12", "--seed", str(1000 + sa),
                               "--epochs", str(CFG["ft_epochs"]), "--lr", str(CFG["ft_lr"]),
                               "--data", CFG["data_cache"], "--dataset", "cifar100", "--bs", str(CFG["bs"]),
                               "--init", init, "--name", tag, "--out", CFG["ft_dir"]]))
FR.run_jobs(jobs, N_GPU, DEVICE == "cuda", poll=5 if DRYRUN else 120)
for j in jobs:      # child weights are only needed until their run finishes
    init = j["args"][j["args"].index("--init") + 1]
    if os.path.exists(j["done"]) and os.path.exists(init):
        os.remove(init)

# %% [markdown]
# ## 4. Analysis

# %%
def analyze():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    # ---------------- Experiment 2 ----------------
    rows = FR.read_log(CFG["plans_path"])
    T = {(r["pair"], r["method"]): r for r in rows}
    ret = lambda p, m: 100 * T[(p, m)]["acc"] / T[(p, m)]["better"]
    say("=" * 100)
    say("EXPERIMENT 2 -- depth plans (Bures, no alignment). Retention = % of the better parent.")
    say("=" * 100)
    for cond in ("same", "cross"):
        ps = sorted({r["pair"] for r in rows if r["condition"] == cond})
        if not ps:
            continue
        say(f"\n--- {cond} initialisation ({len(ps)} pairs) ---")
        say(f"{'plan':<14}{'splits':>8}{'ret t=.5':>10}{'disp t=.5':>11}{'ret@disp*':>11}{'matched':>10}  ret at t=0.4/0.5/0.6")
        # common displacement: the FGW plan's own displacement at t=0.5, per pair
        dstar = {p: T[(p, "plan_fgw_bures_t0.50")]["rel_disp_from_B"] for p in ps if (p, "plan_fgw_bures_t0.50") in T}
        eq = {}
        for plan in CFG["plans"]:
            mk = lambda t: f"plan_{plan}_bures_t{t:.2f}"
            ok = [p for p in ps if all((p, mk(t)) in T for t in CFG["plan_ts"]) and p in dstar]
            if not ok:
                continue
            eq[plan] = {p: FR.interp_at([(T[(p, mk(t))]["rel_disp_from_B"], ret(p, mk(t))) for t in CFG["plan_ts"]],
                                        dstar[p]) for p in ok}
            clamped = sum(not (min(T[(p, mk(t))]["rel_disp_from_B"] for t in CFG["plan_ts"]) <= dstar[p] <=
                               max(T[(p, mk(t))]["rel_disp_from_B"] for t in CFG["plan_ts"])) for p in ok)
            if clamped:
                say(f"  note: {plan}: disp* outside the swept range in {clamped}/{len(ok)} pairs (value clamped)")
            mm = f"plan_{plan}_matched_t0.50"
            say(f"{plan:<14}{np.mean([T[(p, mk(0.5))]['n_split_slots'] for p in ok]):>8.1f}"
                f"{np.mean([ret(p, mk(0.5)) for p in ok]):>10.2f}"
                f"{np.mean([T[(p, mk(0.5))]['rel_disp_from_B'] for p in ok]):>11.3f}"
                f"{np.mean(list(eq[plan].values())):>11.2f}"
                f"{np.mean([ret(p, mm) for p in ok if (p, mm) in T]):>10.2f}  "
                + " / ".join(f"{np.mean([ret(p, mk(t)) for p in ok]):.1f}" for t in CFG["plan_ts"]))
        say("  disp* = the FGW plan's displacement at t=0.5 in the same pair; ret@disp* interpolates each plan's"
            " (displacement, retention) curve over t to that common displacement.")
        v = lambda plan: [ret(p, f"plan_{plan}_bures_t0.50") for p in ps]
        contrasts = [("fgw", "proportional", "FGW - proportional (headline gap)"),
                     ("prop_split", "proportional", "splitting, monotone correspondence"),
                     ("fgw", "fgw_hard", "splitting, FGW correspondence"),
                     ("fgw", "fgw_rowperm", "FGW correspondence vs relabelled blocks"),
                     ("fgw", "prop_split", "FGW vs linear-depth correspondence (both split)"),
                     ("fgw", "fgw_exact", "entropic vs exact FGW")]
        FR.print_family(say, f"[{cond}] plans at t=1/2", [FR.paired(v(a), v(b), f"{a} - {b}: {lab}")
                                                    for a, b, lab in contrasts if a in eq and b in eq])
        FR.print_family(say, f"[{cond}] plans at equal displacement", [
            FR.paired([eq[a][p] for p in ps if p in eq[a] and p in eq[b]],
                      [eq[b][p] for p in ps if p in eq[a] and p in eq[b]], f"{a} - {b}: {lab}")
            for a, b, lab in contrasts if a in eq and b in eq])

    # ---------------- Experiment 3 ----------------
    say("\n" + "=" * 100)
    say(f"EXPERIMENT 3 -- fine-tuning payoff ({CFG['ft_epochs']} epochs, lr {CFG['ft_lr']}, same data order per pair)")
    say("=" * 100)
    runs = {}
    for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")):
        pid, child = os.path.basename(f)[:-5].split("__")
        runs[(pid, child)] = json.load(open(f))["accs"]
    ps = sorted({p for p, _ in runs})
    if not ps:
        say("no fine-tuning results yet"); return
    better = {p: max(PARENTS[("A", int(p.split("_A")[1].split("_")[0]))][1],
                     PARENTS[("B-12", int(p.split("_B")[1]))][1]) for p in ps}
    ens = {}
    for p in ps:      # logit ensemble of the two parents: an upper reference with two forward passes
        sa, sb = int(p.split("_A")[1].split("_")[0]), int(p.split("_B")[1])
        A, B = PARENTS[("A", sa)][0].to(DEVICE).eval(), PARENTS[("B-12", sb)][0].to(DEVICE).eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, DATA["test_x"].shape[0], 1000):
                x = V.normalize(DATA["test_x"][i:i + 1000].to(DEVICE), DATA["spec"])
                pr = (A(x).softmax(-1) + B(x).softmax(-1)).argmax(-1).cpu()
                correct += int((pr == DATA["test_y"][i:i + 1000]).sum())
        A.cpu(); B.cpu()
        ens[p] = 100 * correct / DATA["test_x"].shape[0]
    E = CFG["ft_epochs"]
    show = [e for e in (0, 1, 2, 3, 5, 10, 15) if e <= E]
    say(f"better parent {np.mean(list(better.values())):.2f}%   logit ensemble {np.mean(list(ens.values())):.2f}%  "
        f"(mean over {len(ps)} pairs)")
    say(f"{'child':<16}" + "".join(f"{'ep' + str(e):>9}" for e in show) + f"{'mean 1-' + str(E):>11}{'recover':>10}")
    for child in FT_CHILDREN:
        ok = [p for p in ps if (p, child) in runs]
        if not ok:
            continue
        acc = np.array([runs[(p, child)] for p in ok])
        rec = []
        for p in ok:
            hit = [e for e, a in enumerate(runs[(p, child)]) if a >= better[p]]
            rec.append(hit[0] if hit else None)
        n_never = sum(r is None for r in rec)
        rec_s = f"{np.mean([r for r in rec if r is not None]):.1f}" if n_never < len(rec) else "--"
        say(f"{child:<16}" + "".join(f"{acc[:, e].mean():>9.2f}" for e in show) +
            f"{acc[:, 1:].mean():>11.2f}{rec_s:>7} ({n_never} never)")
    say("  recover = first epoch at which the child reaches the better parent's accuracy (mean over runs that did)")
    get = lambda c, e: [runs[(p, c)][e] for p in ps if (p, c) in runs]
    auc = lambda c: [float(np.mean(runs[(p, c)][1:])) for p in ps if (p, c) in runs]
    fam = []
    for c in ("naive", "full_t0.50", "bures_t0.25", "matched_t0.25"):
        fam.append(FR.paired(get(c, E), get("parentB", E), f"{c} - Parent B fine-tuned, final epoch"))
        fam.append(FR.paired(auc(c), auc("parentB"), f"{c} - Parent B fine-tuned, mean over epochs"))
    FR.print_family(say, "vs spending the same budget on Parent B", fam)
    fam = []
    for c in ("full_t0.50", "bures_t0.25", "matched_t0.25"):
        fam.append(FR.paired(get(c, 1), get("naive", 1), f"{c} - naive, epoch 1"))
        fam.append(FR.paired(get(c, E), get("naive", E), f"{c} - naive, final epoch"))
    FR.print_family(say, "vs naive averaging", fam)

    stem = os.path.join(OUT_DIR, "followup_anchor")
    open(stem + "_report.txt", "w").write("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=150)
        cols = {"naive": "#9a9a9a", "full_t0.50": "#2a6fdb", "bures_t0.25": "#6aa0f0",
                "matched_t0.25": "#c46f1a", "parentB": "#222222"}
        for c in FT_CHILDREN:
            ok = [p for p in ps if (p, c) in runs]
            if ok:
                a = np.array([runs[(p, c)] for p in ok])
                ax.errorbar(range(a.shape[1]), a.mean(0), yerr=a.std(0, ddof=1) if len(ok) > 1 else None,
                            color=cols[c], marker="o", ms=3, lw=1.5, capsize=1.5, label=c)
        ax.axhline(np.mean(list(better.values())), color="#222222", ls=":", lw=1, label="better parent")
        ax.set_xlabel("fine-tuning epoch"); ax.set_ylabel("test accuracy (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(stem + "_finetune.png"); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print(f"\nsaved {stem}_report.txt and {stem}_finetune.png")


analyze()
