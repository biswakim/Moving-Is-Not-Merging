# %% [markdown]
# ## 1. Configuration and inputs

# %%
import os, sys, json, glob, shutil, time, gc, importlib, zipfile
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR, rotalign as RA, msot_plus as MP, alloc as AL
for _m in (ops, V, FR, RA, MP, AL):
    importlib.reload(_m)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 2 pairs, 2 epochs: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("ft_out")
CFG = dict(seeds=[0, 1, 2, 3, 4], condition="cross", epochs=10, lr=3e-4, bs=128, n_curv=256, n_calib=1024,
           ft_dir=os.path.join(OUT_DIR, "finetune_lines"), ckpt_dir=os.path.join(OUT_DIR, "parents"),
           settings=os.environ.get("MSOT_SETTINGS", "tin").split(","))
if QUICK:
    CFG.update(seeds=[0, 1], epochs=2, ft_dir=os.path.join(OUT_DIR, "finetune_lines_QUICK"))
if DRYRUN:
    CFG.update(seeds=[0, 1], epochs=1, n_curv=32, n_calib=32, bs=16, ft_dir=os.path.join(OUT_DIR, "finetune_lines_DRY"))
os.makedirs(CFG["ft_dir"], exist_ok=True)
os.makedirs(CFG["ckpt_dir"], exist_ok=True)

SETTINGS = {"cifar100": ("cifar100", "Parent_"), "tin": ("tin", "tin_Parent_")}

search = [os.environ["MSOT_CKPT_DIR"]] if os.environ.get("MSOT_CKPT_DIR") else ["/kaggle/input"]
want = lambda b: b.endswith(".pth") and ("Parent_A_seed" in b or "Parent_B-12_seed" in b)
for root in search:
    for f in glob.glob(os.path.join(root, "**", "*.pth"), recursive=True):
        b = os.path.basename(f)
        if want(b) and not os.path.exists(os.path.join(CFG["ckpt_dir"], b)):
            shutil.copy(f, os.path.join(CFG["ckpt_dir"], b))
    for z in glob.glob(os.path.join(root, "**", "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    b = os.path.basename(n)
                    if want(b) and not os.path.exists(os.path.join(CFG["ckpt_dir"], b)):
                        with zf.open(n) as src, open(os.path.join(CFG["ckpt_dir"], b), "wb") as dst:
                            shutil.copyfileobj(src, dst)
        except zipfile.BadZipFile:
            pass
    # resume: finished fine-tuning runs from this notebook's earlier output
    for f in glob.glob(os.path.join(root, "**", "finetune*", "*.done"), recursive=True) + \
             glob.glob(os.path.join(root, "**", "finetune*", "*.json"), recursive=True):
        dst = os.path.join(CFG["ft_dir"], os.path.basename(f))
        if os.path.basename(os.path.dirname(f)) == os.path.basename(CFG["ft_dir"]) and not os.path.exists(dst):
            shutil.copy(f, dst)


def have(setting):
    pre = SETTINGS[setting][1]
    return all(os.path.exists(os.path.join(CFG["ckpt_dir"], f"{pre}{c}_seed{s}.pth"))
               for s in CFG["seeds"] for c in ("A", "B-12"))


RUN = [s for s in SETTINGS if s in CFG["settings"] and have(s)]
if not RUN:
    raise SystemExit("No complete set of parent checkpoints found: attach the zips with vit_parents/ "
                     "(CIFAR-100) and/or parents/tin_* (Tiny-ImageNet).")

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable -> switch the accelerator to a GPU.", e)
ops.SINKHORN_DEVICE = DEVICE
N_GPU = max(1, torch.cuda.device_count()) if DEVICE == "cuda" else 1
print(f"settings: {RUN}  device={DEVICE} x{N_GPU}  epochs={CFG['epochs']}  lr={CFG['lr']}")

# %% [markdown]
# ## 2. Build the children and fine-tune them
#
# Independent-initialisation pairs. Every child lies on the same Bures-path family (linear-depth
# split, no alignment); the arms differ only in **how the step is spread over layers and matrices**.
# Arms marked * are compared at the same total displacement as uniform t = 1/2.
#
# * `lines_t50`*: LiNeS-style depth ramp (t grows linearly with depth). The baseline to beat.
# * `lines_t65`: the same ramp at a larger budget (equal displacement to t = 0.65), as a budget sweep
#   so the baseline is not under-tuned.
# * `smooth_layer`*: curvature allocation, smooth version, one t per layer, t ~ sqrt(D)/KL-probe.
#   Every layer gets a positive share.
# * `smooth_group`*: the same, but one t per layer AND matrix group (QKV, attn-out, FFN-in, FFN-out,
#   LayerNorm), so 60 times.
# * `lines_rot`*: the depth ramp after rotating Parent A into Parent B's residual basis.
# * `smooth_group_rot`*: per-group smooth allocation plus rotation (the full method).
# * `paper`: the paper pipeline, as reference.

# %%
FT_CHILDREN = ["lines_t50", "lines_t65", "smooth_layer", "smooth_group", "lines_rot", "smooth_group_rot", "paper"]
_ROT = {}


def build_child(name, A, B, data, pid):
    nh = B.blocks[0].attn.num_heads
    slots = V.slots_prop_split(len(A.blocks), len(B.blocks))
    bA, bB = [V.extract_block(b) for b in A.blocks], [V.extract_block(b) for b in B.blocks]
    if name == "paper":
        ctx = FR.PairContext(A, B, data, pid, DEVICE)
        fs, _ = ctx.plan("fgw")
        return V.msot_fuse(B, bA, bB, fs, nh, "bures", "sinkhorn", 0.02, micro_lam=0.5)[0], {}
    if name.endswith("_rot"):
        if pid not in _ROT:
            calib = FR.calib_batch(data, pid, n=CFG["n_calib"])
            _, fB = MP.collect_stats(B, calib, DEVICE, data["spec"], nh)
            _, fA = MP.collect_stats(A, calib, DEVICE, data["spec"], nh)
            Ar = RA.rotate_residual(A, MP.residual_rotation(fA, fB, "rot"))
            _ROT[pid] = [V.extract_block(b) for b in Ar.blocks]
        bA = _ROT[pid]
    dirs = AL.slot_directions(bA, bB, slots, nh)
    if name.startswith("lines"):
        T, info = AL.ramp_times(dirs, t0=0.65 if name == "lines_t65" else 0.5)
    else:
        calib = FR.calib_batch(data, pid, n=CFG["n_curv"])
        T, info = AL.smooth_times(B, bB, dirs, calib, DEVICE, data["spec"], per_group=(name != "smooth_layer"))
    return AL.child_from(B, bB, dirs, T), info


ZS = {}   # zero-shot facts per pair (parents, ensemble)
for setting in RUN:
    ds, pre = SETTINGS[setting]
    cache = f"/tmp/{ds}/{ds}_uint8.pt"
    if DRYRUN:
        cache = os.path.join(OUT_DIR, f"synth_{ds}.pt")
        V.synthetic_data(cache, ds, n_train=256, n_test=200)
    elif ds == "cifar100":
        V.prepare_cifar100(cache)
    else:
        V.prepare_tinyimagenet(cache)
    data = V.load_data(cache, ds)
    K = CFG["seeds"]
    jobs = []
    for i, sa in enumerate(K):
        sb = K[(i + 1) % len(K)] if CFG["condition"] == "cross" else sa
        pid = f"{setting}_A{sa}_B{sb}"
        A = V.build_vit_parent("A", **V.model_overrides(ds))
        A.load_state_dict(torch.load(os.path.join(CFG["ckpt_dir"], f"{pre}A_seed{sa}.pth"), map_location="cpu"))
        B = V.build_vit_parent("B-12", **V.model_overrides(ds))
        B.load_state_dict(torch.load(os.path.join(CFG["ckpt_dir"], f"{pre}B-12_seed{sb}.pth"), map_location="cpu"))
        A.eval(); B.eval()
        zs_path = os.path.join(CFG["ft_dir"], pid + "__zeroshot.json")
        if not os.path.exists(zs_path):
            accA, accB = V.evaluate(A, data, DEVICE), V.evaluate(B, data, DEVICE)
            json.dump({"acc_A": accA, "acc_B": accB, "ensemble": MP.ensemble_acc(A, B, data, DEVICE)}, open(zs_path, "w"))
        ZS[pid] = json.load(open(zs_path))
        for name in FT_CHILDREN:
            tag = f"{pid}__{name}"
            init = os.path.join(CFG["ft_dir"], tag + ".pth")
            done = os.path.join(CFG["ft_dir"], tag + ".done")
            if not os.path.exists(done) and not os.path.exists(init):
                child, info = build_child(name, A, B, data, pid)
                torch.save(child.state_dict(), init)
                json.dump({**info, "rel_disp_from_B": V.relative_displacement(child, B)},
                          open(os.path.join(CFG["ft_dir"], tag + ".info.json"), "w"))
                print(f"built {tag}: disp {V.relative_displacement(child, B):.3f}")
            jobs.append(dict(name=tag, done=done, log=os.path.join(CFG["ft_dir"], tag + ".log"),
                             args=["--mode", "finetune", "--config", "B-12", "--seed", str(1000 + sa),
                                   "--epochs", str(CFG["epochs"]), "--lr", str(CFG["lr"]),
                                   "--data", cache, "--dataset", ds, "--bs", str(CFG["bs"]),
                                   "--init", init, "--name", tag, "--out", CFG["ft_dir"]]))
    # free this process's GPU memory before the fine-tuning subprocesses start: evaluation caches
    # several GB on GPU 0, which otherwise runs the CIFAR-100 jobs out of memory
    del data
    for _v in ("A", "B", "child"):
        globals().pop(_v, None)
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        print(f"GPU memory held by the notebook before fine-tuning: {torch.cuda.memory_reserved() / 2**30:.2f} GiB")
    FR.run_jobs(jobs, N_GPU, DEVICE == "cuda", poll=5 if DRYRUN else 120)
    for j in jobs:
        init = j["args"][j["args"].index("--init") + 1]
        if os.path.exists(j["done"]) and os.path.exists(init):
            os.remove(init)

# %% [markdown]
# ## 3. Analysis

# %%
report = []
say = lambda s="": (print(s), report.append(s))
LABEL = {"lines_t50": "depth ramp (LiNeS-style), t=1/2 budget", "lines_t65": "depth ramp, t=0.65 budget",
         "smooth_layer": "smooth curvature, per layer", "smooth_group": "smooth curvature, per matrix group",
         "lines_rot": "depth ramp + rotation", "smooth_group_rot": "smooth curvature per group + rotation",
         "paper": "paper pipeline"}
curves = {}
for f in glob.glob(os.path.join(CFG["ft_dir"], "*__zeroshot.json")):
    ZS[os.path.basename(f).split("__")[0]] = json.load(open(f))
for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")):
    tag = os.path.basename(f)[:-5]
    pid, name = tag.split("__")
    curves[(pid, name)] = json.load(open(f))["accs"]
settings_done = sorted({p.split("_A")[0] for p, _ in curves})
for setting in settings_done:
    pids = sorted({p for p, n in curves if p.startswith(setting + "_") and all((p, c) in curves for c in FT_CHILDREN)})
    if not pids:
        continue
    better = {p: max(ZS[p]["acc_A"], ZS[p]["acc_B"]) for p in pids if p in ZS}
    E = CFG["epochs"]
    say(f"\n=== {setting}, independent initialisation, {len(pids)} pairs, {E} epochs at lr {CFG['lr']}")
    say(f"  better parent (untouched) {np.mean(list(better.values())):.2f}%   ensemble "
        f"{np.mean([ZS[p]['ensemble'] for p in pids]):.2f}%")
    show_ep = [e for e in (0, 1, 2, 3, 5, 7, 10, 15) if e <= E]
    say(f"  {'child':<42}" + "".join(f"{'ep' + str(e):>8}" for e in show_ep) + f"{'mean1-E':>9}{'reach':>7}")
    for c in FT_CHILDREN:
        M = np.array([curves[(p, c)] for p in pids])
        reach = [next((e for e in range(E + 1) if M[k, e] >= better[p]), None) for k, p in enumerate(pids)]
        r = [x for x in reach if x is not None]
        say(f"  {LABEL[c]:<42}" + "".join(f"{M[:, e].mean():>8.2f}" for e in show_ep) +
            f"{M[:, 1:].mean():>9.2f}{(f'{np.mean(r):.1f}' if r else '--'):>7}" +
            (f"  ({len(r)}/{len(pids)} reach)" if len(r) < len(pids) else ""))

    def fam_at(ep, label):
        val = lambda c: [curves[(p, c)][ep] if ep is not None else np.mean(curves[(p, c)][1:]) for p in pids]
        fam = [FR.paired(val(a), val("lines_t50"), f"{LABEL[a]} - depth ramp t=1/2")
               for a in FT_CHILDREN if a != "lines_t50"]
        fam += [FR.paired(val(a), val("lines_t65"), f"{LABEL[a]} - depth ramp t=0.65")
                for a in ("smooth_layer", "smooth_group", "smooth_group_rot")]
        fam += [FR.paired(val(a), [better[p] for p in pids], f"{LABEL[a]} - better parent (untouched)")
                for a in FT_CHILDREN]
        FR.print_family(say, f"{setting}: {label} (accuracy points)", fam)

    for ep in sorted({1, 3, E}):
        if ep <= E:
            fam_at(ep, f"after {ep} epoch(s)" + (" (final)" if ep == E else ""))
    fam_at(None, f"mean over epochs 1-{E}")

stem = os.path.join(OUT_DIR, "msot_lines")
open(stem + "_report.txt", "w").write("\n".join(report))

# %% [markdown]
# ## 4. Figure and download

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"lines_t50": "#a142f4", "lines_t65": "#d7aefb", "smooth_layer": "#8ab4f8", "smooth_group": "#1a73e8",
       "lines_rot": "#e37400", "smooth_group_rot": "#188038", "paper": "#5f6368"}
if settings_done:
    fig, axes = plt.subplots(1, len(settings_done), figsize=(5 * len(settings_done), 3.6), squeeze=False)
    for ax, setting in zip(axes[0], settings_done):
        pids = sorted({p for p, n in curves if p.startswith(setting + "_") and all((p, c) in curves for c in FT_CHILDREN)})
        if not pids:
            continue
        for c in FT_CHILDREN:
            M = np.array([curves[(p, c)] for p in pids])
            ax.plot(range(M.shape[1]), M.mean(0), marker="o", ms=3, lw=1.6, color=COL[c], label=LABEL[c],
                    ls="--" if c.startswith("lines") else "-")
        b = np.mean([max(ZS[p]["acc_A"], ZS[p]["acc_B"]) for p in pids])
        e = np.mean([ZS[p]["ensemble"] for p in pids])
        ax.axhline(b, color="k", lw=0.8, ls=":"); ax.axhline(e, color="#188038", lw=0.8, ls=":")
        ax.text(0.2, b, "better parent", fontsize=7, va="bottom"); ax.text(0.2, e, "ensemble", fontsize=7, va="bottom", color="#188038")
        lo = min(b, e) - 12
        ax.set_ylim(lo, e + 2)
        ax.set_title(f"{setting}, independent initialisation", fontsize=9)
        ax.set_xlabel("fine-tuning epoch"); ax.set_ylabel("test accuracy (%)")
    axes[0][0].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(stem + "_curves.png", dpi=200); plt.show()

zp = os.path.join(OUT_DIR, "msot_lines_results.zip")
with zipfile.ZipFile(zp, "w") as zf:
    for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")) + glob.glob(os.path.join(CFG["ft_dir"], "*.json")) + \
             [stem + "_report.txt", stem + "_curves.png"]:
        if os.path.exists(f):
            zf.write(f, os.path.relpath(f, OUT_DIR))
print("download:", zp)
