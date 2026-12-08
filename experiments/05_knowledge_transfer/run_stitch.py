# %% [markdown]
# ## 1. Configuration, inputs and the class split

# %%
import os, sys, json, glob, shutil, time, gc, importlib, zipfile, io
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR, rotalign as RA, msot_plus as MP, alloc as AL, split_lib as SL
for _m in (ops, V, FR, RA, MP, AL, SL):
    importlib.reload(_m)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("stitch_out")
CFG = dict(seeds=[0, 1, 2, 3, 4], ks=[3, 6, 9], k_train=6, n_calib=1024, n_heldout=512, bs=128,
           modes={"S": dict(fracs=[0.01, 0.10], epochs=10, lr=1e-3), "F": dict(fracs=[0.01, 0.10, 1.0], epochs=None, lr=3e-4)},
           epochs_low=20, epochs_full=10,
           ft_dir=os.path.join(OUT_DIR, "finetune_stitch"), ckpt_dir=os.path.join(OUT_DIR, "split_parents"),
           prev_split=os.path.join(OUT_DIR, "prev_finetune_split"), prev_low=os.path.join(OUT_DIR, "prev_finetune_lowdata"))
if QUICK:
    CFG.update(seeds=[0, 1], ks=[6], epochs_low=3, epochs_full=1, ft_dir=os.path.join(OUT_DIR, "finetune_stitch_QUICK"))
    CFG["modes"] = {"S": dict(fracs=[0.01], epochs=2, lr=1e-3), "F": dict(fracs=[0.01], epochs=None, lr=3e-4)}
if DRYRUN:
    CFG.update(seeds=[0, 1], ks=[3, 6], n_calib=32, n_heldout=32, bs=16, epochs_low=1, epochs_full=1,
               ft_dir=os.path.join(OUT_DIR, "finetune_stitch_DRY"),
               ckpt_dir=os.environ.get("MSOT_DRY_PARENTS", os.path.join(OUT_DIR, "split_parents")))
    CFG["modes"] = {"S": dict(fracs=[0.5], epochs=1, lr=1e-3), "F": dict(fracs=[0.5, 1.0], epochs=None, lr=3e-4)}
for d in (CFG["ft_dir"], CFG["ckpt_dir"], CFG["prev_split"], CFG["prev_low"]):
    os.makedirs(d, exist_ok=True)

# inputs, read from folders or from inside zips (nested zips too):
#   split_parents/       the class-split parents (results.zip from the class-split run)       -> required
#   finetune_split/      earlier full-data results (results.zip)                              -> baselines in the report
#   finetune_lowdata/    earlier low-data results (results__3_.zip from the low-data run)     -> baselines in the report
#   finetune_stitch/     this notebook's earlier output                                       -> resume
RESUME = {"split_parents": (CFG["ckpt_dir"], (".pth", ".done")),
          "finetune_split": (CFG["prev_split"], (".done", ".json")),
          "finetune_lowdata": (CFG["prev_low"], (".done", ".json")),
          os.path.basename(CFG["ft_dir"]): (CFG["ft_dir"], (".done", ".json"))}


def _take(path_in_archive, opener):
    parts = path_in_archive.replace("\\", "/").split("/")
    if len(parts) < 2 or parts[-2] not in RESUME:
        return 0
    dst_dir, exts = RESUME[parts[-2]]
    dst = os.path.join(dst_dir, parts[-1])
    if not parts[-1].endswith(exts) or os.path.exists(dst):
        return 0
    with opener() as src, open(dst + ".tmp", "wb") as out:
        shutil.copyfileobj(src, out)
    os.replace(dst + ".tmp", dst)
    return 1


def _from_zip(zf):
    n = 0
    for name in zf.namelist():
        if name.endswith(".zip"):
            try:
                n += _from_zip(zipfile.ZipFile(io.BytesIO(zf.read(name))))
            except zipfile.BadZipFile:
                pass
        else:
            n += _take(name, lambda name=name: zf.open(name))
    return n


n_resumed = 0
for root in [os.environ["MSOT_CKPT_DIR"]] if os.environ.get("MSOT_CKPT_DIR") else ["/kaggle/input"]:
    for f in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if f.endswith(".zip"):
            try:
                n_resumed += _from_zip(zipfile.ZipFile(f))
            except zipfile.BadZipFile:
                pass
        elif os.path.isfile(f):
            n_resumed += _take(os.path.relpath(f, root), lambda f=f: open(f, "rb"))
print(f"resumed {n_resumed} file(s) from attached inputs; earlier baselines found: "
      f"{len(glob.glob(os.path.join(CFG['prev_split'], '*.done')))} full-data, {len(glob.glob(os.path.join(CFG['prev_low'], '*.done')))} low-data")

ck = lambda c, s: os.path.join(CFG["ckpt_dir"], f"split_Parent_{c}_seed{s}.pth")
missing = [ck(c, s) for s in CFG["seeds"] for c in ("A", "B-12") if not os.path.exists(ck(c, s))]
if missing:
    raise SystemExit("Class-split parents not found: attach results.zip (it holds split_parents/). Missing: "
                     + ", ".join(os.path.basename(m) for m in missing))

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable -> switch the accelerator to a GPU.", e)
ops.SINKHORN_DEVICE = DEVICE
N_GPU = max(1, torch.cuda.device_count()) if DEVICE == "cuda" else 1

ds = "tin"
cache = f"/tmp/{ds}/{ds}_uint8.pt"
if DRYRUN:
    cache = os.path.join(OUT_DIR, f"synth_{ds}.pt")
    V.synthetic_data(cache, ds, n_train=512, n_test=200)
else:
    V.prepare_tinyimagenet(cache)
OV = V.model_overrides(ds)
cls_A, cls_B, group_of = SL.make_split(OV["num_classes"])
gfile = os.path.join(OUT_DIR, "split_groups.pt")
torch.save(group_of, gfile)
ftag = lambda f: f"f{int(round(f * 100)):02d}"
print(f"device={DEVICE} x{N_GPU}")

# %% [markdown]
# ## 2. Zero-shot ablation grid (no labels, no training)
#
# The stitched child: Parent B's embedding and first **k** blocks form a shared trunk; one branch is the
# rest of Parent B, the other a **linear stitch** into Parent A's blocks from **j** on, then A's head.
# A's logits score A's classes and B's logits B's classes (one label-free offset balances them), or the
# two branches' probabilities are summed.
#
# Ablations, all fitted from 1,024 unlabelled images (token features of the same images in both parents):
# * where to cut: k = 3, 6, 9 of Parent B's 12 blocks;
# * which Parent-A block to enter: the **FGW depth plan** (A's block best matched to B's block k) or proportional depth;
# * the stitch: **bures_paired** (ours: the Gaussian OT map, pushes B's feature distribution exactly onto
#   A's, rotation chosen by the pairing), **bures** (plain Gaussian OT, unpaired), **procrustes**,
#   **lstsq** (ridge least squares, the usual stitching baseline), **identity**;
# * combining: routed by class vs summed probabilities;
# * **control**: the same architecture with Parent A's branch replaced by a randomly initialised one.
#
# The held-out stitch fit error (1 − R²) is reported for each stitch.

# %%
INITS = ["bures_paired", "bures", "procrustes", "lstsq", "identity"]
data = V.load_data(cache, ds)
ZS = {}
for i, sa in enumerate(CFG["seeds"]):
    sb = CFG["seeds"][(i + 1) % len(CFG["seeds"])]
    pid = f"stitch_A{sa}_B{sb}"
    zs_path = os.path.join(CFG["ft_dir"], pid + "__zeroshot.json")
    train_inits = {c: os.path.join(CFG["ft_dir"], f"{pid}__{c}.pt")
                   for c in ("st_bures_paired", "st_bures", "st_lstsq", "st_procrustes", "st_randbranch")}
    need = any(not os.path.exists(os.path.join(CFG["ft_dir"], f"{pid}__{c}__{m}{ftag(f)}.done"))
               for c in train_inits for m, mc in CFG["modes"].items() for f in mc["fracs"]
               if not (m == "S" and c == "st_randbranch"))
    if os.path.exists(zs_path) and not need:
        ZS[pid] = json.load(open(zs_path)); continue
    t0 = time.time()
    A = V.build_vit_parent("A", **OV); A.load_state_dict(torch.load(ck("A", sa), map_location="cpu")); A.eval()
    B = V.build_vit_parent("B-12", **OV); B.load_state_dict(torch.load(ck("B-12", sb), map_location="cpu")); B.eval()
    nh = B.blocks[0].attn.num_heads
    spec = data["spec"]
    cal_id = pid.replace("stitch_", "splitcross_")             # the same calibration images as the earlier runs
    calib = FR.calib_batch(data, cal_id, n=CFG["n_calib"])
    held = FR.calib_batch(data, cal_id + "_heldout", n=CFG["n_calib"] + CFG["n_heldout"])[CFG["n_calib"]:]
    _, fB = MP.collect_stats(B, calib, DEVICE, spec, nh); _, fA = MP.collect_stats(A, calib, DEVICE, spec, nh)
    _, hB = MP.collect_stats(B, held, DEVICE, spec, nh); _, hA = MP.collect_stats(A, held, DEVICE, spec, nh)
    # FGW depth plan between A's 6 blocks and B's 12 (the paper's macro plan)
    ctx = FR.PairContext(A, B, data, cal_id, DEVICE)
    M_, C1, C2 = ctx.graph()
    T, _ = ops.fgw_plan(M_, C1, C2, alpha=ctx.alpha, epsilon=ctx.eps_fgw)
    T = np.asarray(T)
    m, n = len(A.blocks), len(B.blocks)
    j_of = {"fgw": lambda k: int(min(m - 1, np.argmax(T[:, k - 1]) + 1)),
            "prop": lambda k: int(min(m - 1, max(1, round(k * m / n))))}
    zs = {"parent_A": SL.eval_groups(A, data, DEVICE, group_of), "parent_B": SL.eval_groups(B, data, DEVICE, group_of),
          "ensemble": SL.ensemble_groups(A, B, data, DEVICE, group_of), "grid": [], "fgw_plan": np.round(T, 4).tolist()}
    for k in CFG["ks"]:
        for rule in ("fgw", "prop"):
            j = j_of[rule](k)
            if rule == "prop" and j == j_of["fgw"](k):
                continue                                          # identical to the FGW cut
            for init in INITS:
                W, b = SL.fit_stitch(fB[k], fA[j], init)          # feats[k] = output of block k-1
                err = SL.stitch_fit_error(W, b, hB[k], hA[j])
                for comb in ("routed", "probsum"):
                    st = SL.make_stitched(B, A, k, j, cls_A, W, b, calib, DEVICE, spec, comb)
                    zs["grid"].append(dict(k=k, j=j, rule=rule, init=init, combine=comb, fit_err=err,
                                           blocks=st.n_blocks(), **SL.eval_groups(st, data, DEVICE, group_of)))
                    if k == CFG["k_train"] and rule == "fgw" and comb == "routed" and f"st_{init}" in train_inits:
                        torch.save(st, train_inits[f"st_{init}"])
                    del st
    # control: Parent A's branch replaced by a freshly initialised network of A's architecture
    k, j = CFG["k_train"], j_of["fgw"](CFG["k_train"])
    torch.manual_seed(4242 + sb)
    Rnd = V.build_vit_parent("A", **OV)
    W, b = SL.fit_stitch(fB[k], fA[j], "identity")
    st = SL.make_stitched(B, Rnd, k, j, cls_A, W, b, calib, DEVICE, spec, "routed")
    zs["grid"].append(dict(k=k, j=j, rule="fgw", init="random_branch", combine="routed", fit_err=None,
                           blocks=st.n_blocks(), **SL.eval_groups(st, data, DEVICE, group_of)))
    torch.save(st, train_inits["st_randbranch"])
    zs["j_train"] = j
    json.dump(zs, open(zs_path, "w"))
    ZS[pid] = zs
    best = max((g for g in zs["grid"] if g["combine"] == "routed"), key=lambda g: g["all"])
    print(f"{pid}: {time.time() - t0:.0f}s  ensemble {zs['ensemble']['all']:.1f}  best routed stitch "
          f"{best['all']:.1f} (k={best['k']}, j={best['j']}, {best['init']})  FGW j for k={CFG['ks']}: "
          f"{[j_of['fgw'](k) for k in CFG['ks']]}")
    del A, B, ctx
    gc.collect()

# %% [markdown]
# ## 3. Train the stitched children (k = 6, FGW entry point)
#
# * **S** (stitch only): only the stitch and the offset train (16k parameters); both parents stay frozen.
#   1% and 10% of the training images, 10 epochs.
# * **F** (full): every weight trains. 1% and 10% (20 epochs) and all images (10 epochs), the protocols of
#   the earlier low-data and full-data runs, so their numbers serve as baselines.
#
# Children: `st_bures_paired` (ours), `st_bures`, `st_procrustes`, `st_lstsq`, and the control `st_randbranch`
# (full training only). About 4 hours on two T4s; resumable.

# %%
TRAIN = ["st_bures_paired", "st_bures", "st_procrustes", "st_lstsq", "st_randbranch"]
jobs = []
for i, sa in enumerate(CFG["seeds"]):
    sb = CFG["seeds"][(i + 1) % len(CFG["seeds"])]
    pid = f"stitch_A{sa}_B{sb}"
    for mode, mc in CFG["modes"].items():
        for f in mc["fracs"]:
            for c in TRAIN:
                if mode == "S" and c == "st_randbranch":
                    continue
                tag = f"{pid}__{c}__{mode}{ftag(f)}"
                ep = mc["epochs"] or (CFG["epochs_full"] if f >= 1.0 else CFG["epochs_low"])
                args = ["--mode", "finetune", "--config", "stitch", "--seed", str(1000 + sa), "--epochs", str(ep),
                        "--lr", str(mc["lr"]), "--data", cache, "--dataset", ds, "--bs", str(CFG["bs"]),
                        "--groups", gfile, "--init", os.path.join(CFG["ft_dir"], f"{pid}__{c}.pt"),
                        "--name", tag, "--out", CFG["ft_dir"]]
                if f < 1.0:
                    args += ["--train_frac", str(f), "--subset_seed", str(500 + sa)]
                if mode == "S":
                    args += ["--train_only", "stitch.,beta"]
                jobs.append(dict(name=tag, done=os.path.join(CFG["ft_dir"], tag + ".done"),
                                 log=os.path.join(CFG["ft_dir"], tag + ".log"), init=args[args.index("--init") + 1], args=args))
del data
gc.collect()
if DEVICE == "cuda":
    torch.cuda.empty_cache()
FR.run_jobs(jobs, N_GPU, DEVICE == "cuda", poll=5 if DRYRUN else 120)
for init in {j["init"] for j in jobs}:
    if all(os.path.exists(j["done"]) for j in jobs if j["init"] == init) and os.path.exists(init):
        os.remove(init)

# %% [markdown]
# ## 4. Analysis

# %%
report = []
say = lambda s="": (print(s), report.append(s))
for f in glob.glob(os.path.join(CFG["ft_dir"], "*__zeroshot.json")):
    ZS[os.path.basename(f).split("__")[0]] = json.load(open(f))
pids = sorted(ZS)
acc = lambda p, key: ZS[p][key]["all"]
say(f"=== Stitching class-split parents (Tiny-ImageNet, independent pairs, {len(pids)} pairs)")
say(f"  parent A {np.mean([acc(p, 'parent_A') for p in pids]):.2f}   parent B {np.mean([acc(p, 'parent_B') for p in pids]):.2f}   "
    f"ensemble {np.mean([acc(p, 'ensemble') for p in pids]):.2f}  (ensemble cost: 18 blocks; Parent B: 12)")

# zero-shot grid
say("\n  zero-shot grid: accuracy all / A half / B half, held-out stitch fit error (1 - R^2), blocks; mean over pairs")
keys = sorted({(g["k"], g["rule"], g["init"], g["combine"]) for p in pids for g in ZS[p]["grid"]},
              key=lambda t: (t[0], t[1] != "fgw", t[3], (INITS + ["random_branch"]).index(t[2])))
GRID = {}
for key in keys:
    rows = [next((g for g in ZS[p]["grid"] if (g["k"], g["rule"], g["init"], g["combine"]) == key), None) for p in pids]
    if any(r is None for r in rows):
        continue
    GRID[key] = rows
    fe = [r["fit_err"] for r in rows if r["fit_err"] is not None]
    say(f"  k={key[0]:<2} {key[1]:<4} j={np.mean([r['j'] for r in rows]):.1f}  {key[2]:<13} {key[3]:<8}"
        f"{np.mean([r['all'] for r in rows]):>7.2f}{np.mean([r['A_half'] for r in rows]):>7.2f}{np.mean([r['B_half'] for r in rows]):>7.2f}"
        f"{(np.mean(fe) if fe else float('nan')):>8.3f}{rows[0]['blocks']:>4}")
zv = lambda key: [r["all"] for r in GRID[key]]
kt = CFG["k_train"]
fam = []
for k in CFG["ks"]:
    if (k, "fgw", "bures_paired", "routed") in GRID:
        for other in ("bures", "procrustes", "lstsq", "identity"):
            fam.append(FR.paired(zv((k, "fgw", "bures_paired", "routed")), zv((k, "fgw", other, "routed")), f"k={k}: bures_paired - {other}"))
        if (k, "prop", "bures_paired", "routed") in GRID:
            fam.append(FR.paired(zv((k, "fgw", "bures_paired", "routed")), zv((k, "prop", "bures_paired", "routed")), f"k={k}: FGW entry - proportional entry"))
        fam.append(FR.paired(zv((k, "fgw", "bures_paired", "routed")), zv((k, "fgw", "bures_paired", "probsum")), f"k={k}: routed - summed probabilities"))
        fam.append(FR.paired(zv((k, "fgw", "bures_paired", "routed")), [acc(p, "ensemble") for p in pids], f"k={k}: bures_paired - ensemble"))
if (kt, "fgw", "random_branch", "routed") in GRID:
    fam.append(FR.paired(zv((kt, "fgw", "bures_paired", "routed")), zv((kt, "fgw", "random_branch", "routed")), f"k={kt}: bures_paired - CONTROL random branch"))
FR.print_family(say, "zero-shot (accuracy points, all 200 classes)", fam)

# trained children
curves, gfin = {}, {}
for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")):
    pid, c, mf = os.path.basename(f)[:-5].split("__")
    mm = json.load(open(f)); curves[(pid, c, mf)] = mm["accs"]; gfin[(pid, c, mf)] = (mm.get("group_accs") or [[np.nan, np.nan]])[-1]
# earlier baselines on the same pairs, images and seeds
PREV = {}
for f in glob.glob(os.path.join(CFG["prev_low"], "*.done")):
    pid, c, fr = os.path.basename(f)[:-5].split("__")
    PREV[(pid.replace("low_", "stitch_"), c, "F" + fr)] = json.load(open(f))
for f in glob.glob(os.path.join(CFG["prev_split"], "*.done")):
    pid, c = os.path.basename(f)[:-5].split("__")
    if pid.startswith("splitcross_"):
        PREV[(pid.replace("splitcross_", "stitch_"), c, "Ff100")] = json.load(open(f))
LBL = {"st_bures_paired": "STITCH bures_paired (ours)", "st_bures": "stitch bures (unpaired)", "st_procrustes": "stitch procrustes",
       "st_lstsq": "stitch least squares", "st_randbranch": "CONTROL: stitch to random branch",
       "rand_head": "earlier CONTROL: random ramp + head", "rot65_head": "earlier best fusion (rotation + ramp + head)",
       "A_ft": "Parent A fine-tuned", "B_ft": "Parent B fine-tuned", "msot": "MSOT pipeline (paper)"}
for mode, mc in CFG["modes"].items():
    for f in mc["fracs"]:
        mf = f"{mode}{ftag(f)}"
        kids = [c for c in TRAIN if not (mode == "S" and c == "st_randbranch")]
        P = [p for p in pids if all((p, c, mf) in curves for c in kids)]
        if not P:
            continue
        base = [c for c in ("rand_head", "rot65_head", "A_ft", "B_ft", "msot") if all((p, c, "F" + ftag(f)) in PREV for p in P)]
        say(f"\n--- {'stitch only' if mode == 'S' else 'full fine-tuning'}, {f:.0%} of the training images ({len(P)} pairs)")
        say(f"  {'child':<44}{'ep0':>8}{'ep1':>8}{'final':>8}{'mean':>8}{'A half':>8}{'B half':>8}")
        val = {}
        for c in kids:
            M = np.array([curves[(p, c, mf)] for p in P]); G = np.array([gfin[(p, c, mf)] for p in P])
            val[c] = M
            say(f"  {LBL[c]:<44}{M[:, 0].mean():>8.2f}{M[:, 1].mean():>8.2f}{M[:, -1].mean():>8.2f}{M[:, 1:].mean():>8.2f}"
                f"{G[:, 0].mean():>8.2f}{G[:, 1].mean():>8.2f}")
        for c in base:
            M = np.array([PREV[(p, c, "F" + ftag(f))]["accs"] for p in P])
            G = np.array([(PREV[(p, c, "F" + ftag(f))].get("group_accs") or [[np.nan, np.nan]])[-1] for p in P])
            val[c] = M
            say(f"  {LBL[c] + ' (earlier run)':<44}{M[:, 0].mean():>8.2f}{M[:, 1].mean():>8.2f}{M[:, -1].mean():>8.2f}{M[:, 1:].mean():>8.2f}"
                f"{G[:, 0].mean():>8.2f}{G[:, 1].mean():>8.2f}")
        ens = [acc(p, "ensemble") for p in P]
        fin = lambda c: list(val[c][:, -1])
        fam = [FR.paired(fin("st_bures_paired"), fin(c), f"ours - {LBL[c]}") for c in kids if c != "st_bures_paired"]
        fam += [FR.paired(fin("st_bures_paired"), fin(c), f"ours - {LBL[c]}") for c in base]
        if "A_ft" in base and "B_ft" in base:
            fam.append(FR.paired(fin("st_bures_paired"), [max(a, b) for a, b in zip(fin("A_ft"), fin("B_ft"))], "ours - better fine-tuned parent"))
        fam.append(FR.paired(fin("st_bures_paired"), ens, "ours - ensemble (zero-shot)"))
        fam.append(FR.paired(fin("st_lstsq"), ens, "least squares - ensemble (zero-shot)"))
        FR.print_family(say, f"{mf}: final accuracy (points, all 200 classes)", fam)
        gA = lambda c: [gfin[(p, c, mf)][0] for p in P]
        famA = [FR.paired(gA("st_bures_paired"), gA(c), f"ours - {LBL[c]}") for c in kids if c != "st_bures_paired"]
        FR.print_family(say, f"{mf}: final accuracy on Parent A's 100 classes", famA)

stem = os.path.join(OUT_DIR, "msot_stitch")
open(stem + "_report.txt", "w").write("\n".join(report))

# %% [markdown]
# ## 5. Figure and download

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
if GRID:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for init, col in zip(INITS, ["#1a73e8", "#a142f4", "#e37400", "#188038", "#9aa0a6"]):
        ks = [k for k in CFG["ks"] if (k, "fgw", init, "routed") in GRID]
        ax.plot(ks, [np.mean(zv((k, "fgw", init, "routed"))) for k in ks], marker="o", color=col, label=init)
    ax.axhline(np.mean([acc(p, "ensemble") for p in pids]), color="k", ls=":", lw=0.8)
    ax.text(CFG["ks"][0], np.mean([acc(p, "ensemble") for p in pids]), "ensemble", fontsize=7, va="bottom")
    ax.set_xlabel("trunk depth k (Parent B blocks shared)"); ax.set_ylabel("zero-shot accuracy, 200 classes (%)")
    ax.set_title("zero-shot stitching (FGW entry point, routed)", fontsize=9); ax.legend(fontsize=7)
    ax = axes[1]
    for mode, mc in CFG["modes"].items():
        for c, col in (("st_bures_paired", "#1a73e8"), ("st_lstsq", "#188038"), ("st_randbranch", "#9aa0a6")):
            fr = [f for f in mc["fracs"] if all((p, c, f"{mode}{ftag(f)}") in curves for p in pids)]
            if fr:
                ax.plot([100 * f for f in fr], [np.mean([curves[(p, c, f"{mode}{ftag(f)}")][-1] for p in pids]) for f in fr],
                        marker="o", color=col, ls="-" if mode == "F" else "--", label=f"{LBL[c]} [{mode}]")
    for c, col in (("rand_head", "#5f6368"),):
        fr = [f for f in CFG["modes"]["F"]["fracs"] if all((p, c, "F" + ftag(f)) in PREV for p in pids)]
        if fr:
            ax.plot([100 * f for f in fr], [np.mean([PREV[(p, c, "F" + ftag(f))]["accs"][-1] for p in pids]) for f in fr],
                    marker="s", color=col, ls=":", label=LBL[c])
    ax.axhline(np.mean([acc(p, "ensemble") for p in pids]), color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("% of training images"); ax.set_ylabel("final accuracy, 200 classes (%)")
    ax.set_title("after training (S: stitch only, F: full)", fontsize=9); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(stem + "_summary.png", dpi=200); plt.show()

zp = os.path.join(OUT_DIR, "msot_stitch_results.zip")
with zipfile.ZipFile(zp, "w") as zf:
    for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")) + glob.glob(os.path.join(CFG["ft_dir"], "*.json")) + \
             [stem + "_report.txt", stem + "_summary.png"]:
        if os.path.exists(f):
            zf.write(f, os.path.relpath(f, OUT_DIR))
print("download:", zp)
