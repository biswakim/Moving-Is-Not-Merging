# %% [markdown]
# ## 1. Configuration, data and the class split

# %%
import os, sys, json, glob, shutil, time, gc, importlib, zipfile, copy
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR, rotalign as RA, msot_plus as MP, alloc as AL, split_lib as SL
for _m in (ops, V, FR, RA, MP, AL, SL):
    importlib.reload(_m)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 2 pairs, short training: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("split_out")
CFG = dict(seeds=[0, 1, 2, 3, 4], conditions=os.environ.get("MSOT_CONDITIONS", "cross,same").split(","),
           parent_epochs={"A": 60, "B-12": 100}, epochs=10, lr=3e-4, bs=128, n_calib=1024,
           ft_dir=os.path.join(OUT_DIR, "finetune_split"), ckpt_dir=os.path.join(OUT_DIR, "split_parents"))
if QUICK:
    CFG.update(seeds=[0, 1], parent_epochs={"A": 6, "B-12": 6}, epochs=2,
               ft_dir=os.path.join(OUT_DIR, "finetune_split_QUICK"), ckpt_dir=os.path.join(OUT_DIR, "split_parents_QUICK"))
if DRYRUN:
    CFG.update(seeds=[0, 1], parent_epochs={"A": 1, "B-12": 1}, epochs=1, n_calib=32, bs=16,
               ft_dir=os.path.join(OUT_DIR, "finetune_split_DRY"), ckpt_dir=os.path.join(OUT_DIR, "split_parents_DRY"))
for d in (CFG["ft_dir"], CFG["ckpt_dir"]):
    os.makedirs(d, exist_ok=True)

# resume: parents and finished fine-tuning runs from this notebook's earlier output, as folders or
# inside attached zips (results.zip, and the msot_split_results.zip inside it)
RESUME = {os.path.basename(CFG["ckpt_dir"]): (CFG["ckpt_dir"], (".pth", ".done")),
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
            import io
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
print(f"resumed {n_resumed} file(s) from attached inputs")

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
split_files = {k: os.path.join(OUT_DIR, f"split_{k}.pt") for k in ("A", "B", "groups")}
torch.save(cls_A, split_files["A"]); torch.save(cls_B, split_files["B"]); torch.save(group_of, split_files["groups"])
print(f"device={DEVICE} x{N_GPU}  conditions={CFG['conditions']}  Parent A: {len(cls_A)} classes, Parent B: {len(cls_B)} classes")

# %% [markdown]
# ## 2. Train the class-split parents
#
# Parent A (6 layers) sees only its 100 classes, Parent B (12 layers) only the other 100, with the paper's
# recipe (60 / 100 epochs). The test set is always all 200 classes; logs also give each half's accuracy.
# About 2 hours on two T4s; skipped when the parents are attached from an earlier run.

# %%
ck = lambda c, s: os.path.join(CFG["ckpt_dir"], f"split_Parent_{c}_seed{s}.pth")
jobs = []
for c, sub in (("B-12", "B"), ("A", "A")):          # the long runs first
    for s in CFG["seeds"]:
        name = f"split_Parent_{c}_seed{s}"
        jobs.append(dict(name=name, done=os.path.join(CFG["ckpt_dir"], name + ".done"),
                         log=os.path.join(CFG["ckpt_dir"], name + ".log"),
                         args=["--mode", "train", "--config", c, "--seed", str(s), "--epochs", str(CFG["parent_epochs"][c]),
                               "--data", cache, "--dataset", ds, "--bs", str(CFG["bs"]), "--subset", split_files[sub],
                               "--groups", split_files["groups"], "--name", name, "--out", CFG["ckpt_dir"]]))
FR.run_jobs(jobs, N_GPU, DEVICE == "cuda", poll=5 if DRYRUN else 120)
for j in jobs:
    m = json.load(open(j["done"]))
    print(f"{j['name']}: all {m['test_acc']:.2f}%  own half / other half {m.get('group_accs', [[None, None]])[-1]}")

# %% [markdown]
# ## 3. Build the children
#
# Every child has Parent B's architecture (12 layers) except `A_ft`. All are then fine-tuned 10 epochs on
# **all 200 classes** with the same recipe and data order.
#
# | child | what it is |
# |---|---|
# | `B_ft` | Parent B as it is (baseline: fine-tune the deeper parent) |
# | `A_ft` | Parent A as it is (baseline: fine-tune the shallower parent) |
# | `B_head` | Parent B with the class-stitched head: isolates what A's head alone brings |
# | `rand_head` | **control**: B ramped toward a random network at the same displacement as `rot65_head`, stitched head |
# | `rot65_head` | **ours**: A rotated into B's basis, Bures depth ramp (t = 0.65 budget), stitched head |
# | `rot80_head` | the same at the t = 0.8 budget |
# | `ramp65` | the previous best: unaligned Bures depth ramp, B's head |
# | `naive` | naive averaging (paper baseline) |
# | `msot` | the paper's MSOT pipeline (FGW + Bures + Sinkhorn, t = 1/2) |
# | `ramp65_head` | shared initialisation only: Bures depth ramp + stitched head, **no rotation** (the parents start in the same basis) |
#
# `rot65_head − rand_head` asks whether Parent A's **layers** carry knowledge random weights cannot
# supply; `B_head − B_ft` measures the head alone.

# %%
CHILDREN = ["B_ft", "A_ft", "B_head", "rand_head", "rot65_head", "rot80_head", "ramp65", "naive", "msot"]
# shared initialisation: the parents start in the same residual basis, so also try the ramp + stitched head
# without the Procrustes rotation (A's own head rows)
CHILDREN_OF = {"cross": CHILDREN, "same": CHILDREN + ["ramp65_head"]}


def build_children(A, B, data, pid, sb, cond):
    nh = B.blocks[0].attn.num_heads
    spec = data["spec"]
    slots = V.slots_prop_split(len(A.blocks), len(B.blocks))
    bA, bB = [V.extract_block(b) for b in A.blocks], [V.extract_block(b) for b in B.blocks]
    calib = FR.calib_batch(data, pid, n=CFG["n_calib"])            # unlabelled images from all classes
    _, fB = MP.collect_stats(B, calib, DEVICE, spec, nh)
    _, fA = MP.collect_stats(A, calib, DEVICE, spec, nh)
    R = MP.residual_rotation(fA, fB, "rot")
    Ar = RA.rotate_residual(A, R)
    bAr = [V.extract_block(b) for b in Ar.blocks]
    dirs = AL.slot_directions(bA, bB, slots, nh)
    dirs_r = AL.slot_directions(bAr, bB, slots, nh)
    T65, _ = AL.ramp_times(dirs, t0=0.65, t_max=0.8)
    Tr65, _ = AL.ramp_times(dirs_r, t0=0.65, t_max=0.8)
    Tr80, _ = AL.ramp_times(dirs_r, t0=0.8, t_max=1.0)
    rdirs = AL.random_directions(B, bB, seed=777 + sb, overrides=OV)
    Trand, _ = AL.ramp_times_target(rdirs, AL.total_sq(dirs_r, Tr65), t_max=1.0)
    stitch = lambda m: SL.stitch_head(m, Ar, cls_A, calib, DEVICE, spec)
    out = {"B_ft": (B, {}), "A_ft": (A, {})}
    m, beta = stitch(B); out["B_head"] = (m, {"beta": beta})
    m, beta = stitch(AL.child_from(B, bB, rdirs, Trand)); out["rand_head"] = (m, {"beta": beta, "t": np.round(Trand[:, 0], 3).tolist()})
    m, beta = stitch(AL.child_from(B, bB, dirs_r, Tr65)); out["rot65_head"] = (m, {"beta": beta, "t": np.round(Tr65[:, 0], 3).tolist()})
    m, beta = stitch(AL.child_from(B, bB, dirs_r, Tr80)); out["rot80_head"] = (m, {"beta": beta, "t": np.round(Tr80[:, 0], 3).tolist()})
    out["ramp65"] = (AL.child_from(B, bB, dirs, T65), {"t": np.round(T65[:, 0], 3).tolist()})
    if "ramp65_head" in CHILDREN_OF[cond]:
        m, beta = SL.stitch_head(out["ramp65"][0], A, cls_A, calib, DEVICE, spec)
        out["ramp65_head"] = (m, {"beta": beta, "t": np.round(T65[:, 0], 3).tolist()})
    out["naive"] = (V.naive_average(A, B), {})
    ctx = FR.PairContext(A, B, data, pid, DEVICE)
    fs, _ = ctx.plan("fgw")
    out["msot"] = (V.msot_fuse(B, bA, bB, fs, nh, "bures", "sinkhorn", 0.02, micro_lam=0.5)[0], {})
    return out


data = V.load_data(cache, ds)
ZS = {}
jobs = []
for cond in CFG["conditions"]:
    for i, sa in enumerate(CFG["seeds"]):
        sb = CFG["seeds"][(i + 1) % len(CFG["seeds"])] if cond == "cross" else sa
        pid = f"split{cond}_A{sa}_B{sb}"
        zs_path = os.path.join(CFG["ft_dir"], pid + "__zeroshot.json")
        todo = [c for c in CHILDREN_OF[cond] if not os.path.exists(os.path.join(CFG["ft_dir"], f"{pid}__{c}.done"))
                and not os.path.exists(os.path.join(CFG["ft_dir"], f"{pid}__{c}.pth"))]
        if todo or not os.path.exists(zs_path):
            A = V.build_vit_parent("A", **OV); A.load_state_dict(torch.load(ck("A", sa), map_location="cpu")); A.eval()
            B = V.build_vit_parent("B-12", **OV); B.load_state_dict(torch.load(ck("B-12", sb), map_location="cpu")); B.eval()
            t0 = time.time()
            kids = build_children(A, B, data, pid, sb, cond)
            zs = {"parent_A": SL.eval_groups(A, data, DEVICE, group_of), "parent_B": SL.eval_groups(B, data, DEVICE, group_of),
                  "ensemble": SL.ensemble_groups(A, B, data, DEVICE, group_of)}
            for c, (m, info) in kids.items():
                zs[c] = {**SL.eval_groups(m, data, DEVICE, group_of), **info,
                         "rel_disp_from_B": V.relative_displacement(m, B) if c != "A_ft" else None}
                if c in todo:
                    torch.save(m.state_dict(), os.path.join(CFG["ft_dir"], f"{pid}__{c}.pth"))
            json.dump(zs, open(zs_path, "w"))
            print(f"{pid}: built in {time.time() - t0:.0f}s  zero-shot all-200: " +
                  "  ".join(f"{c} {zs[c]['all']:.1f}" for c in ["parent_A", "parent_B", "ensemble"] + CHILDREN_OF[cond]))
            del kids, A, B
            gc.collect()
        ZS[pid] = json.load(open(zs_path))
        for c in CHILDREN_OF[cond]:
            tag = f"{pid}__{c}"
            jobs.append(dict(name=tag, done=os.path.join(CFG["ft_dir"], tag + ".done"), log=os.path.join(CFG["ft_dir"], tag + ".log"),
                             args=["--mode", "finetune", "--config", "A" if c == "A_ft" else "B-12", "--seed", str(1000 + sa),
                                   "--epochs", str(CFG["epochs"]), "--lr", str(CFG["lr"]), "--data", cache, "--dataset", ds,
                                   "--bs", str(CFG["bs"]), "--groups", split_files["groups"],
                                   "--init", os.path.join(CFG["ft_dir"], tag + ".pth"), "--name", tag, "--out", CFG["ft_dir"]]))

# %% [markdown]
# ## 4. Fine-tune every child on all 200 classes
#
# About 1 hour per pair on two T4s. Runs already finished (attached from the earlier output) are skipped:
# with `results.zip` attached, only the 50 shared-initialisation runs are left, about 2.5 hours. Resumable.

# %%
del data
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
# ## 5. Analysis

# %%
report = []
say = lambda s="": (print(s), report.append(s))
LABEL = {"B_ft": "Parent B, fine-tuned", "A_ft": "Parent A, fine-tuned (6 layers)",
         "B_head": "Parent B + stitched head", "rand_head": "CONTROL: random ramp + stitched head",
         "rot65_head": "OURS: rotation + Bures ramp 0.65 + head", "rot80_head": "rotation + Bures ramp 0.8 + head",
         "ramp65": "Bures ramp 0.65, B head (previous)", "naive": "naive averaging", "msot": "MSOT pipeline (paper)",
         "ramp65_head": "Bures ramp 0.65 + head, no rotation"}
curves, gcurves = {}, {}
for f in glob.glob(os.path.join(CFG["ft_dir"], "*__zeroshot.json")):
    ZS[os.path.basename(f).split("__")[0]] = json.load(open(f))
for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")):
    pid, name = os.path.basename(f)[:-5].split("__")
    m = json.load(open(f))
    curves[(pid, name)] = m["accs"]
    gcurves[(pid, name)] = m.get("group_accs")
E = CFG["epochs"]
for cond in CFG["conditions"]:
    KIDS = CHILDREN_OF[cond]
    pids = sorted({p for p, n in curves if p.startswith(f"split{cond}_") and all((p, c) in curves for c in KIDS)})
    if not pids:
        continue
    say(f"\n=== Tiny-ImageNet class split ({len(cls_A)} + {len(cls_B)} classes), "
        f"{'independent' if cond == 'cross' else 'shared'} initialisation, {len(pids)} pairs, fine-tuning {E} epochs on all classes")
    say("\n  zero-shot (before fine-tuning), accuracy on all 200 classes / on A's half / on B's half; % predicted into A's half")
    for c in ["parent_A", "parent_B", "ensemble"] + KIDS:
        z = [ZS[p][c] for p in pids]
        say(f"  {LABEL.get(c, c):<44}{np.mean([q['all'] for q in z]):>7.2f}{np.mean([q['A_half'] for q in z]):>8.2f}"
            f"{np.mean([q['B_half'] for q in z]):>8.2f}{np.mean([q['pred_in_A'] for q in z]):>8.1f}" +
            (f"   disp {np.mean([q['rel_disp_from_B'] for q in z]):.3f}" if z[0].get("rel_disp_from_B") is not None else ""))
    show_ep = [e for e in (0, 1, 2, 3, 5, 7, 10) if e <= E]
    say(f"\n  fine-tuning curves (all 200 classes)\n  {'child':<44}" + "".join(f"{'ep' + str(e):>8}" for e in show_ep) +
        f"{'mean1-E':>9}{'A half':>8}{'B half':>8}")
    for c in KIDS:
        M = np.array([curves[(p, c)] for p in pids])
        G = np.array([gcurves[(p, c)][-1] for p in pids]) if gcurves[(pids[0], c)] else np.full((len(pids), 2), np.nan)
        say(f"  {LABEL[c]:<44}" + "".join(f"{M[:, e].mean():>8.2f}" for e in show_ep) +
            f"{M[:, 1:].mean():>9.2f}{G[:, 0].mean():>8.2f}{G[:, 1].mean():>8.2f}")

    def fam_at(ep, label):
        val = lambda c: [curves[(p, c)][ep] if ep is not None else np.mean(curves[(p, c)][1:]) for p in pids]
        best_parent = [max(a, b) for a, b in zip(val("A_ft"), val("B_ft"))]
        fam = [FR.paired(val("rot65_head"), val("rand_head"), "ours - CONTROL random ramp + head (do A's layers matter?)"),
               FR.paired(val("rot80_head"), val("rand_head"), "rotation ramp 0.8 + head - CONTROL"),
               FR.paired(val("rot65_head"), val("B_head"), "ours - B + head (layers beyond the head)"),
               FR.paired(val("B_head"), val("B_ft"), "B + head - B (the head alone)"),
               FR.paired(val("rand_head"), val("B_head"), "CONTROL - B + head (warm restart)"),
               FR.paired(val("rot65_head"), val("ramp65"), "ours - previous ramp (rotation + head)")]
        if "ramp65_head" in KIDS:
            fam += [FR.paired(val("ramp65_head"), val("rand_head"), "ramp + head, no rotation - CONTROL"),
                    FR.paired(val("ramp65_head"), val("rot65_head"), "no rotation - with rotation")]
        fam += [FR.paired(val(c), best_parent, f"{LABEL[c]} - better fine-tuned parent")
                for c in KIDS if c not in ("A_ft", "B_ft")]
        fam += [FR.paired(val(c), [ZS[p]["ensemble"]["all"] for p in pids], f"{LABEL[c]} - ensemble (zero-shot)")
                for c in ("rot65_head", "rot80_head", "rand_head") + (("ramp65_head",) if "ramp65_head" in KIDS else ())]
        FR.print_family(say, f"{label} (accuracy points, all 200 classes)", fam)

    for ep in sorted(e for e in {1, 3, E} if e <= E):
        fam_at(ep, f"after {ep} epoch(s)" + (" (final)" if ep == E else ""))
    fam_at(None, f"mean over epochs 1-{E}")
    zs_val = lambda c: [ZS[p][c]["all"] for p in pids]
    FR.print_family(say, "zero-shot (accuracy points, all 200 classes)",
                    [FR.paired(zs_val(c), [max(ZS[p]["parent_A"]["all"], ZS[p]["parent_B"]["all"]) for p in pids],
                               f"{LABEL[c]} - better parent") for c in ("B_head", "rand_head", "rot65_head", "rot80_head", "naive", "msot")
                     + (("ramp65_head",) if "ramp65_head" in KIDS else ())] +
                    [FR.paired(zs_val("rot65_head"), zs_val("rand_head"), "ours - CONTROL")])

stem = os.path.join(OUT_DIR, "msot_split")
open(stem + "_report.txt", "w").write("\n".join(report))

# %% [markdown]
# ## 6. Figure and download

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"B_ft": "#202124", "A_ft": "#80868b", "B_head": "#5f6368", "rand_head": "#9aa0a6", "rot65_head": "#1a73e8",
       "rot80_head": "#174ea6", "ramp65": "#a142f4", "naive": "#e37400", "msot": "#188038", "ramp65_head": "#d93025"}
conds = [c for c in CFG["conditions"] if any(p.startswith(f"split{c}_") for p, _ in curves)]
if conds:
    fig, axes = plt.subplots(1, len(conds), figsize=(5.5 * len(conds), 3.8), squeeze=False)
    for ax, cond in zip(axes[0], conds):
        pids = sorted({p for p, n in curves if p.startswith(f"split{cond}_") and all((p, c) in curves for c in CHILDREN_OF[cond])})
        if not pids:
            continue
        for c in CHILDREN_OF[cond]:
            M = np.array([curves[(p, c)] for p in pids])
            ax.plot(range(M.shape[1]), M.mean(0), marker="o", ms=3, lw=2.0 if c == "rot65_head" else 1.3, color=COL[c],
                    label=LABEL[c], ls="--" if c in ("rand_head", "B_ft", "A_ft") else "-")
        e = np.mean([ZS[p]["ensemble"]["all"] for p in pids])
        ax.axhline(e, color="#188038", lw=0.8, ls=":"); ax.text(0.2, e, "ensemble (zero-shot)", fontsize=7, va="bottom", color="#188038")
        ax.set_title(f"class split, {'independent' if cond == 'cross' else 'shared'} initialisation", fontsize=9)
        ax.set_xlabel("fine-tuning epoch (all 200 classes)"); ax.set_ylabel("test accuracy (%)")
    axes[0][0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(stem + "_curves.png", dpi=200); plt.show()

zp = os.path.join(OUT_DIR, "msot_split_results.zip")
with zipfile.ZipFile(zp, "w") as zf:
    for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")) + glob.glob(os.path.join(CFG["ft_dir"], "*.json")) + \
             glob.glob(os.path.join(CFG["ckpt_dir"], "*.done")) + [stem + "_report.txt", stem + "_curves.png"]:
        if os.path.exists(f):
            zf.write(f, os.path.relpath(f, OUT_DIR))
print("download:", zp)
print("parent checkpoints stay in", CFG["ckpt_dir"], "(kept in this notebook's output for resuming)")
