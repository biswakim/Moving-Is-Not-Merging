# %% [markdown]
# ## 1. Configuration and inputs

# %%
import os, sys, json, glob, shutil, time, gc, importlib, zipfile, zlib
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR, rotalign as RA, msot_plus as MP
for _m in (ops, V, FR, RA, MP):
    importlib.reload(_m)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 2 seeds, small calibration set: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("plus_out")
CFG = dict(seeds=[0, 1, 2, 3, 4], n_calib=1024, n_curv=256, alpha=0.9, conditions=("same", "cross"),
           results=os.path.join(OUT_DIR, "msot_plus_results.jsonl"),
           ckpt_dir=os.path.join(OUT_DIR, "parents"))
if QUICK:
    CFG.update(seeds=[0, 1], n_calib=256, n_curv=128, results=os.path.join(OUT_DIR, "msot_plus_QUICK.jsonl"))
if DRYRUN:
    CFG.update(seeds=[0, 1], n_calib=64, n_curv=32, conditions=("cross",), results=os.path.join(OUT_DIR, "msot_plus_DRY.jsonl"))
os.makedirs(CFG["ckpt_dir"], exist_ok=True)

SETTINGS = {   # name: (dataset, checkpoint prefix)
    "cifar100": ("cifar100", "Parent_"),
    "tin": ("tin", "tin_Parent_"),
}

# Parent checkpoints from the earlier runs (attach their outputs / results zips via "Add Input")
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


def have(setting):
    pre = SETTINGS[setting][1]
    return all(os.path.exists(os.path.join(CFG["ckpt_dir"], f"{pre}{c}_seed{s}.pth"))
               for s in CFG["seeds"] for c in ("A", "B-12"))


RUN = [s for s in SETTINGS if have(s)]
if not RUN:
    print("Files under /kaggle/input (first 40):")
    for i, f in enumerate(sorted(glob.glob("/kaggle/input/**/*", recursive=True))[:40]):
        print("  ", f)
    raise SystemExit("No complete set of parent checkpoints found. Attach the outputs of the earlier ViT "
                     "re-run (vit_parents/Parent_*_seed*.pth) and/or the Tiny-ImageNet run "
                     "(parents/tin_Parent_*_seed*.pth), as notebook outputs or uploaded zips.")

# resume from this notebook's own earlier output, if attached
if os.path.isdir("/kaggle/input") and not os.path.exists(CFG["results"]):
    for f in glob.glob("/kaggle/input/**/" + os.path.basename(CFG["results"]), recursive=True)[:1]:
        shutil.copy(f, CFG["results"]); print("resuming from", f)

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable -> switch the accelerator to a GPU.", e)
ops.SINKHORN_DEVICE = DEVICE
print(f"settings with checkpoints: {RUN}  device={DEVICE}  QUICK={QUICK} DRYRUN={DRYRUN}")

# %% [markdown]
# ## 2. The children
#
# All children use the order-preserving linear-depth split (idea 5) unless marked *paper*,
# and t = 1/2 unless marked t25. `rot` = Parent A rotated into Parent B's residual basis
# (Procrustes on calibration activations), `perm` = best permutation instead.
# `gb` = activation-weighted Gaussian barycenter (idea 1), `rep` = Bures repair of the
# LayerNorm outputs (idea 2), `curv` = curvature-allocated per-slot steps at the same
# total displacement (idea 4).

# %%
METHODS = [
    "base_naive", "base_paper", "base_bures", "base_bures_t25", "base_matched", "base_eucl_hung",
    "rot_bures", "perm_bures", "rot_matched", "rot_eucl_hung",
    "gb", "rot_gb", "perm_gb", "rot_gb_t25",
    "base_bures_repB", "rot_bures_rep", "rot_gb_rep",
    "base_bures_curv", "rot_bures_curv_rep",
]


def run_pair(setting, cond, sa, sb, data, P, log_path):
    pid = f"{setting}:{cond}:A{sa}-B{sb}"
    done = {r["method"] for r in FR.read_log(log_path) if r.get("pair") == pid}
    todo = [m for m in METHODS if m not in done]
    if not todo:
        print(f"[{pid}] cached"); return
    spec = data["spec"]
    A, accA = P[("A", sa)]
    B, accB = P[("B-12", sb)]
    nh = B.blocks[0].attn.num_heads
    m, n = len(A.blocks), len(B.blocks)
    slots = V.slots_prop_split(m, n)
    calib = FR.calib_batch(data, pid, n=CFG["n_calib"])
    t0 = time.time()
    sB, fB = MP.collect_stats(B, calib, DEVICE, spec, nh)
    sA, fA = MP.collect_stats(A, calib, DEVICE, spec, nh)
    bA, bB = [V.extract_block(b) for b in A.blocks], [V.extract_block(b) for b in B.blocks]
    Rr, Rp = MP.residual_rotation(fA, fB, "rot"), MP.residual_rotation(fA, fB, "perm")
    Ar, Ap = RA.rotate_residual(A, Rr), RA.rotate_residual(A, Rp)
    bAr, bAp = [V.extract_block(b) for b in Ar.blocks], [V.extract_block(b) for b in Ap.blocks]
    sAr, _ = MP.collect_stats(Ar, calib, DEVICE, spec, nh)
    sAp, _ = MP.collect_stats(Ap, calib, DEVICE, spec, nh)
    prep = time.time() - t0
    # diagnostics (test images, never used for fusion)
    te = data["test_x"][:64]
    zA, zB = V.residual_features(A, te, DEVICE, spec), V.residual_features(B, te, DEVICE, spec)
    I = torch.eye(zA.shape[1], dtype=torch.float64)
    diag = dict(align_identity=RA.alignment_score(I, zA, zB), align_rot=RA.alignment_score(Rr, zA, zB),
                align_perm=RA.alignment_score(Rp, zA, zB),
                accA_rot=V.evaluate(Ar, data, DEVICE), accA_perm=V.evaluate(Ap, data, DEVICE),
                ensemble=MP.ensemble_acc(A, B, data, DEVICE), prep_seconds=round(prep, 1))
    better = max(accA, accB)
    base = dict(setting=setting, condition=cond, pair=pid, seed_A=sa, seed_B=sb, acc_A=accA, acc_B=accB,
                better=better, **diag)
    print(f"[{pid}] A={accA:.2f} B={accB:.2f} ens={diag['ensemble']:.2f} | align I/rot/perm = "
          f"{diag['align_identity']:.2f}/{diag['align_rot']:.2f}/{diag['align_perm']:.2f} | "
          f"rotated A acc {diag['accA_rot']:.2f} (perm {diag['accA_perm']:.2f}) | prep {prep:.0f}s")
    curv_cache = {}

    def curv(blocksA):
        key = id(blocksA)
        if key not in curv_cache:
            curv_cache[key] = MP.curvature_allocation(B, blocksA, bB, slots, nh, "bures", "none",
                                                      calib[:CFG["n_curv"]], DEVICE, spec)
        return curv_cache[key]

    def fuse(blocksA, syn, ali, t=0.5):
        return V.msot_fuse(B, blocksA, bB, slots, nh, syn, ali, 0.02, micro_lam=1 - t)[0]

    def build(meth):
        info = {}
        if meth == "base_naive":
            return V.naive_average(A, B), info
        if meth == "base_paper":
            ctx = FR.PairContext(A, B, data, pid, DEVICE)
            fs, _ = ctx.plan("fgw")
            return V.msot_fuse(B, bA, bB, fs, nh, "bures", "sinkhorn", 0.02, micro_lam=0.5)[0], info
        table = {"base_bures": (bA, "bures", "none", 0.5), "base_bures_t25": (bA, "bures", "none", 0.25),
                 "base_matched": (bA, "euclid_matched", "none", 0.5), "base_eucl_hung": (bA, "euclidean", "hungarian", 0.5),
                 "rot_bures": (bAr, "bures", "none", 0.5), "perm_bures": (bAp, "bures", "none", 0.5),
                 "rot_matched": (bAr, "euclid_matched", "none", 0.5), "rot_eucl_hung": (bAr, "euclidean", "hungarian", 0.5)}
        if meth in table:
            blocksA, syn, ali, t = table[meth]
            return fuse(blocksA, syn, ali, t), info
        gbt = {"gb": (bA, sA, 0.5), "rot_gb": (bAr, sAr, 0.5), "perm_gb": (bAp, sAp, 0.5),
               "rot_gb_t25": (bAr, sAr, 0.25)}
        if meth in gbt:
            blocksA, statsA, t = gbt[meth]
            return MP.gb_child(B, blocksA, bB, statsA, sB, slots, nh, t=t, alpha=CFG["alpha"]), info
        if meth == "base_bures_repB":
            return MP.repair(fuse(bA, "bures", "none"), calib, DEVICE, spec, nh,
                             MP.repair_targets(sA, sB, slots, 0.5, use_A=False)), info
        if meth == "rot_bures_rep":
            return MP.repair(fuse(bAr, "bures", "none"), calib, DEVICE, spec, nh,
                             MP.repair_targets(sAr, sB, slots, 0.5)), info
        if meth == "rot_gb_rep":
            c = MP.gb_child(B, bAr, bB, sAr, sB, slots, nh, t=0.5, alpha=CFG["alpha"])
            return MP.repair(c, calib, DEVICE, spec, nh, MP.repair_targets(sAr, sB, slots, 0.5)), info
        if meth == "base_bures_curv":
            ts, info = curv(bA)
            return MP.fuse_per_slot(B, bA, bB, slots, nh, "bures", "none", ts), info
        if meth == "rot_bures_curv_rep":
            ts, info = curv(bAr)
            c = MP.fuse_per_slot(B, bAr, bB, slots, nh, "bures", "none", ts)
            return MP.repair(c, calib, DEVICE, spec, nh, MP.repair_targets(sAr, sB, slots, 0.5)), info
        raise ValueError(meth)

    _, predB = V.evaluate(B, data, DEVICE, return_preds=True)
    for meth in todo:
        t1 = time.time()
        child, info = build(meth)
        acc, pc = V.evaluate(child, data, DEVICE, return_preds=True)
        row = {**base, "method": meth, "acc": acc, "ret": 100 * acc / better,
               "rel_disp_from_B": V.relative_displacement(child, B),
               "agree_B": float((pc == predB).float().mean()), **info, "seconds": round(time.time() - t1, 1)}
        FR.log_row(row, log_path)
        print(f"   {meth:<22} acc={acc:6.2f}  ret={row['ret']:6.1f}%  disp={row['rel_disp_from_B']:.3f}  "
              f"{row['seconds']:.1f}s")
        del child
        gc.collect()


# %% [markdown]
# ## 3. Run (resumable: finished children are skipped)

# %%
for setting in RUN:
    ds = SETTINGS[setting][0]
    cache = f"/tmp/{ds}/{ds}_uint8.pt"
    if DRYRUN:
        cache = os.path.join(OUT_DIR, f"synth_{ds}.pt")
        V.synthetic_data(cache, ds, n_train=256, n_test=200)
    elif ds == "cifar100":
        V.prepare_cifar100(cache)
    else:
        V.prepare_tinyimagenet(cache)
    data = V.load_data(cache, ds)
    P = {}
    for s in CFG["seeds"]:
        for c in ("A", "B-12"):
            mdl = V.build_vit_parent(c, **V.model_overrides(ds))
            mdl.load_state_dict(torch.load(os.path.join(CFG["ckpt_dir"], f"{SETTINGS[setting][1]}{c}_seed{s}.pth"),
                                           map_location="cpu"))
            P[(c, s)] = (mdl.eval(), V.evaluate(mdl, data, DEVICE))
    print(setting, {f"{c}{s}": round(a, 2) for (c, s), (_, a) in P.items()})
    K = CFG["seeds"]
    for cond in CFG["conditions"]:
        for i, s in enumerate(K):
            run_pair(setting, cond, s, s if cond == "same" else K[(i + 1) % len(K)], data, P, CFG["results"])
    del data, P
    gc.collect()

# %% [markdown]
# ## 4. Analysis: paired tests (unit = parent pair, Holm within family)

# %%
rows = FR.read_log(CFG["results"])
report = []
say = lambda s="": (print(s), report.append(s))
LABEL = {
    "base_naive": "naive averaging", "base_paper": "paper pipeline (FGW, Bures, Sinkhorn)",
    "base_bures": "Bures", "base_bures_t25": "Bures t=1/4", "base_matched": "matched Euclidean",
    "base_eucl_hung": "Euclidean + Hungarian", "rot_bures": "rot + Bures", "perm_bures": "perm + Bures",
    "rot_matched": "rot + matched Euclidean", "rot_eucl_hung": "rot + Euclidean + Hungarian",
    "gb": "Gaussian barycenter", "rot_gb": "rot + Gaussian barycenter", "perm_gb": "perm + Gaussian barycenter",
    "rot_gb_t25": "rot + Gaussian barycenter t=1/4", "base_bures_repB": "Bures + repair (to B)",
    "rot_bures_rep": "rot + Bures + repair", "rot_gb_rep": "rot + Gaussian barycenter + repair",
    "base_bures_curv": "Bures, curvature-allocated", "rot_bures_curv_rep": "rot + Bures curv. + repair",
}
COMPONENTS = [
    ("rot_bures", "base_bures", "rotation, under Bures"),
    ("perm_bures", "base_bures", "permutation, under Bures"),
    ("rot_eucl_hung", "base_eucl_hung", "rotation, under Euclidean + Hungarian"),
    ("base_bures", "base_matched", "Bures - matched Euclidean (equal displacement), no rotation"),
    ("rot_bures", "rot_matched", "Bures - matched Euclidean (equal displacement), rotated"),
    ("gb", "base_bures", "Gaussian barycenter - Bures, no rotation"),
    ("rot_gb", "gb", "rotation, under Gaussian barycenter"),
    ("rot_gb", "rot_bures", "Gaussian barycenter - Bures, rotated"),
    ("base_bures_repB", "base_bures", "repair, under Bures"),
    ("rot_gb_rep", "rot_gb", "repair, under rotated Gaussian barycenter"),
    ("base_bures_curv", "base_bures", "curvature allocation (same displacement)"),
]


def by_pair(setting, cond, meth, key="ret"):
    return {r["pair"]: r[key] for r in rows if r["setting"] == setting and r["condition"] == cond and r["method"] == meth}


def comp(setting, cond, a, b, label, key="ret"):
    x, y = by_pair(setting, cond, a, key), by_pair(setting, cond, b, key)
    k = sorted(set(x) & set(y))
    return FR.paired([x[i] for i in k], [y[i] for i in k], label)


for setting in sorted({r["setting"] for r in rows}):
    for cond in CFG["conditions"]:
        sub = [r for r in rows if r["setting"] == setting and r["condition"] == cond]
        if not sub:
            continue
        pairs_ = sorted({r["pair"] for r in sub})
        first = {r["pair"]: r for r in sub}
        say(f"\n=== {setting}, {'shared' if cond == 'same' else 'independent'} initialisation  (n={len(pairs_)} pairs)")
        say(f"  better parent {np.mean([first[p]['better'] for p in pairs_]):.2f}%   ensemble "
            f"{np.mean([first[p]['ensemble'] for p in pairs_]):.2f}%   residual alignment score identity/rot/perm "
            f"{np.mean([first[p]['align_identity'] for p in pairs_]):.2f}/{np.mean([first[p]['align_rot'] for p in pairs_]):.2f}/"
            f"{np.mean([first[p]['align_perm'] for p in pairs_]):.2f}   rotated-A acc "
            f"{np.mean([first[p]['accA_rot'] for p in pairs_]):.2f} (A {np.mean([first[p]['acc_A'] for p in pairs_]):.2f})")
        say(f"  {'child':<42}{'acc':>8}{'ret%':>8}{'disp':>8}{'agree_B':>9}")
        for meth in METHODS:
            rr = [r for r in sub if r["method"] == meth]
            if rr:
                say(f"  {LABEL[meth]:<42}{np.mean([r['acc'] for r in rr]):>8.2f}{np.mean([r['ret'] for r in rr]):>8.1f}"
                    f"{np.mean([r['rel_disp_from_B'] for r in rr]):>8.3f}{np.mean([r['agree_B'] for r in rr]):>9.3f}")
        tag = f"{setting}/{cond}"
        FR.print_family(say, f"{tag}: components (retention points)",
                        [comp(setting, cond, a, b, lab) for a, b, lab in COMPONENTS])
        new = [m for m in METHODS if not m.startswith("base_")]
        FR.print_family(say, f"{tag}: each new child minus the paper pipeline",
                        [comp(setting, cond, m, "base_paper", f"{LABEL[m]} - paper pipeline") for m in new])
        FR.print_family(say, f"{tag}: each new child minus naive averaging",
                        [comp(setting, cond, m, "base_naive", f"{LABEL[m]} - naive") for m in new])
        better = {p: first[p]["better"] for p in pairs_}
        fam = []
        for m in new:
            x = by_pair(setting, cond, m, "acc")
            k = sorted(set(x) & set(better))
            fam.append(FR.paired([x[i] for i in k], [better[i] for i in k], f"{LABEL[m]} - better parent (acc)"))
        FR.print_family(say, f"{tag}: does any child beat the better parent? (accuracy points)", fam)

open(os.path.join(OUT_DIR, "msot_plus_report.txt"), "w").write("\n".join(report))

# %% [markdown]
# ## 5. Figure and download

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
show = ["base_naive", "base_paper", "base_bures", "base_matched", "rot_bures", "rot_eucl_hung", "gb", "rot_gb",
        "rot_gb_rep", "base_bures_curv", "rot_bures_curv_rep"]
panels = [(s, c) for s in sorted({r["setting"] for r in rows}) for c in CFG["conditions"]
          if any(r["setting"] == s and r["condition"] == c for r in rows)]
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6), sharey=True, squeeze=False)
    for ax, (s, c) in zip(axes[0], panels):
        mu = [np.mean(list(by_pair(s, c, m).values()) or [np.nan]) for m in show]
        sd = [np.std(list(by_pair(s, c, m).values()) or [np.nan]) for m in show]
        col = ["#9aa0a6" if m.startswith("base_") else "#1a73e8" for m in show]
        ax.barh(range(len(show)), mu, xerr=sd, color=col, height=0.7)
        ax.axvline(100, color="k", lw=0.8, ls=":")
        ax.set_title(f"{s}, {'shared' if c == 'same' else 'independent'}", fontsize=9)
        ax.set_xlabel("retention (% of better parent)", fontsize=8)
        ax.invert_yaxis()
    axes[0][0].set_yticks(range(len(show)))
    axes[0][0].set_yticklabels([LABEL[m] for m in show], fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "msot_plus.png"), dpi=200)
    plt.show()

zp = os.path.join(OUT_DIR, "msot_plus_results.zip")
with zipfile.ZipFile(zp, "w") as zf:
    for f in (CFG["results"], os.path.join(OUT_DIR, "msot_plus_report.txt"), os.path.join(OUT_DIR, "msot_plus.png")):
        if os.path.exists(f):
            zf.write(f, os.path.basename(f))
print("download:", zp)
