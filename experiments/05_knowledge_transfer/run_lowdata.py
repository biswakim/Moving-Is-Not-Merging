# %% [markdown]
# ## 1. Configuration, parents and the class split

# %%
import os, sys, json, glob, shutil, time, gc, importlib, zipfile, io
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
import msot_ops as ops, vit_lib as V, fuse_runner as FR, rotalign as RA, msot_plus as MP, alloc as AL, split_lib as SL
for _m in (ops, V, FR, RA, MP, AL, SL):
    importlib.reload(_m)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # 1 pair, 1% only: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: synthetic images, CPU

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("lowdata_out")
CFG = dict(seeds=[0, 1, 2, 3, 4], fracs=[0.01, 0.05, 0.10], epochs=20, lr=3e-4, bs=128, n_calib=1024,
           ft_dir=os.path.join(OUT_DIR, "finetune_lowdata"), ckpt_dir=os.path.join(OUT_DIR, "split_parents"))
if QUICK:
    CFG.update(seeds=[0, 1], fracs=[0.01], epochs=5, ft_dir=os.path.join(OUT_DIR, "finetune_lowdata_QUICK"))
if DRYRUN:
    CFG.update(seeds=[0, 1], fracs=[0.25, 0.5], epochs=1, n_calib=32, bs=16, ft_dir=os.path.join(OUT_DIR, "finetune_lowdata_DRY"),
               ckpt_dir=os.environ.get("MSOT_DRY_PARENTS", os.path.join(OUT_DIR, "split_parents")))
for d in (CFG["ft_dir"], CFG["ckpt_dir"]):
    os.makedirs(d, exist_ok=True)

# inputs: the class-split parents (split_parents/ in results.zip) and, to resume, this notebook's earlier
# output (finetune_lowdata/); read from folders or from inside zips, nested zips included
RESUME = {"split_parents": (CFG["ckpt_dir"], (".pth", ".done")),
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
print(f"resumed {n_resumed} file(s) from attached inputs")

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
cls_A, cls_B, group_of = SL.make_split(OV["num_classes"])      # the same fixed split the parents used
gfile = os.path.join(OUT_DIR, "split_groups.pt")
torch.save(group_of, gfile)
print(f"device={DEVICE} x{N_GPU}  fractions={CFG['fracs']}  epochs={CFG['epochs']}")

# %% [markdown]
# ## 2. Build the children (as in the class-split run)
#
# Independent-initialisation pairs (Parent A seed s with Parent B seed s+1), the same children as before:
#
# | child | what it is |
# |---|---|
# | `B_ft`, `A_ft` | the parents as they are |
# | `B_head` | Parent B with the class-stitched head (A's rows for A's classes) |
# | `rand_head` | **control**: B ramped toward random weights at the displacement of `rot65_head`, stitched head (shrink-and-perturb with a depth schedule) |
# | `rot65_head` | **ours**: A rotated into B's basis, Bures depth ramp (t = 0.65 budget), stitched head |
# | `rot80_head` | the same at the t = 0.8 budget |
# | `ramp65_head` | Bures depth ramp + stitched head, no rotation |
# | `naive` | naive averaging |
# | `msot` | the paper's MSOT pipeline |
#
# Each is then fine-tuned for 20 epochs on **1%, 5% or 10%** of the training images of all 200 classes
# (5, 25 or 50 per class; the same images for every child of a pair). The question: once relearning is
# expensive, does Parent A's knowledge beat a random restart?

# %%
CHILDREN = ["B_ft", "A_ft", "B_head", "rand_head", "rot65_head", "rot80_head", "ramp65_head", "naive", "msot"]


def build_children(A, B, data, pid, sb):
    nh = B.blocks[0].attn.num_heads
    spec = data["spec"]
    slots = V.slots_prop_split(len(A.blocks), len(B.blocks))
    bA, bB = [V.extract_block(b) for b in A.blocks], [V.extract_block(b) for b in B.blocks]
    calib = FR.calib_batch(data, pid.replace("low_", "splitcross_"), n=CFG["n_calib"])   # same images as the class-split run
    _, fB = MP.collect_stats(B, calib, DEVICE, spec, nh)
    _, fA = MP.collect_stats(A, calib, DEVICE, spec, nh)
    Ar = RA.rotate_residual(A, MP.residual_rotation(fA, fB, "rot"))
    bAr = [V.extract_block(b) for b in Ar.blocks]
    dirs = AL.slot_directions(bA, bB, slots, nh)
    dirs_r = AL.slot_directions(bAr, bB, slots, nh)
    T65, _ = AL.ramp_times(dirs, t0=0.65, t_max=0.8)
    Tr65, _ = AL.ramp_times(dirs_r, t0=0.65, t_max=0.8)
    Tr80, _ = AL.ramp_times(dirs_r, t0=0.8, t_max=1.0)
    rdirs = AL.random_directions(B, bB, seed=777 + sb, overrides=OV)
    Trand, _ = AL.ramp_times_target(rdirs, AL.total_sq(dirs_r, Tr65), t_max=1.0)
    st = lambda m, src=Ar: SL.stitch_head(m, src, cls_A, calib, DEVICE, spec)[0]
    out = {"B_ft": B, "A_ft": A, "B_head": st(B), "rand_head": st(AL.child_from(B, bB, rdirs, Trand)),
           "rot65_head": st(AL.child_from(B, bB, dirs_r, Tr65)), "rot80_head": st(AL.child_from(B, bB, dirs_r, Tr80)),
           "ramp65_head": st(AL.child_from(B, bB, dirs, T65), A), "naive": V.naive_average(A, B)}
    ctx = FR.PairContext(A, B, data, pid.replace("low_", "splitcross_"), DEVICE)
    fs, _ = ctx.plan("fgw")
    out["msot"] = V.msot_fuse(B, bA, bB, fs, nh, "bures", "sinkhorn", 0.02, micro_lam=0.5)[0]
    return out


ftag = lambda f: f"f{int(round(f * 100)):02d}"
data = V.load_data(cache, ds)
ZS, jobs = {}, []
for i, sa in enumerate(CFG["seeds"]):
    sb = CFG["seeds"][(i + 1) % len(CFG["seeds"])]
    pid = f"low_A{sa}_B{sb}"
    zs_path = os.path.join(CFG["ft_dir"], pid + "__zeroshot.json")
    need = any(not os.path.exists(os.path.join(CFG["ft_dir"], f"{pid}__{c}__{ftag(f)}.done"))
               for c in CHILDREN for f in CFG["fracs"])
    if need or not os.path.exists(zs_path):
        A = V.build_vit_parent("A", **OV); A.load_state_dict(torch.load(ck("A", sa), map_location="cpu")); A.eval()
        B = V.build_vit_parent("B-12", **OV); B.load_state_dict(torch.load(ck("B-12", sb), map_location="cpu")); B.eval()
        t0 = time.time()
        kids = build_children(A, B, data, pid, sb)
        zs = {"ensemble": SL.ensemble_groups(A, B, data, DEVICE, group_of)}
        for c, m in kids.items():
            zs[c] = SL.eval_groups(m, data, DEVICE, group_of)
            torch.save(m.state_dict(), os.path.join(CFG["ft_dir"], f"{pid}__{c}.pth"))
        json.dump(zs, open(zs_path, "w"))
        print(f"{pid}: built in {time.time() - t0:.0f}s  zero-shot: " + "  ".join(f"{c} {zs[c]['all']:.1f}" for c in CHILDREN))
        del kids, A, B
        gc.collect()
    ZS[pid] = json.load(open(zs_path))
    for f in CFG["fracs"]:
        for c in CHILDREN:
            tag = f"{pid}__{c}__{ftag(f)}"
            jobs.append(dict(name=tag, done=os.path.join(CFG["ft_dir"], tag + ".done"), log=os.path.join(CFG["ft_dir"], tag + ".log"),
                             init=os.path.join(CFG["ft_dir"], f"{pid}__{c}.pth"),
                             args=["--mode", "finetune", "--config", "A" if c == "A_ft" else "B-12", "--seed", str(1000 + sa),
                                   "--epochs", str(CFG["epochs"]), "--lr", str(CFG["lr"]), "--data", cache, "--dataset", ds,
                                   "--bs", str(CFG["bs"]), "--groups", gfile, "--train_frac", str(f),
                                   "--subset_seed", str(500 + sa), "--init", os.path.join(CFG["ft_dir"], f"{pid}__{c}.pth"),
                                   "--name", tag, "--out", CFG["ft_dir"]]))

# %% [markdown]
# ## 3. Fine-tune (low data)
#
# 135 short runs, about 2 hours on two T4s. Resumable.

# %%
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
LABEL = {"B_ft": "Parent B, fine-tuned", "A_ft": "Parent A, fine-tuned (6 layers)",
         "B_head": "Parent B + stitched head", "rand_head": "CONTROL: random ramp + stitched head",
         "rot65_head": "OURS: rotation + Bures ramp 0.65 + head", "rot80_head": "rotation + Bures ramp 0.8 + head",
         "ramp65_head": "Bures ramp 0.65 + head, no rotation", "naive": "naive averaging", "msot": "MSOT pipeline (paper)"}
curves, gfin = {}, {}
for f in glob.glob(os.path.join(CFG["ft_dir"], "*__zeroshot.json")):
    ZS[os.path.basename(f).split("__")[0]] = json.load(open(f))
for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")):
    pid, c, fr = os.path.basename(f)[:-5].split("__")
    m = json.load(open(f))
    curves[(pid, c, fr)] = m["accs"]
    gfin[(pid, c, fr)] = (m.get("group_accs") or [[np.nan, np.nan]])[-1]
E = CFG["epochs"]
pids_all = sorted(ZS)
say(f"=== Tiny-ImageNet class split, independent initialisation: LOW-DATA fine-tuning ({E} epochs on a fraction of all 200 classes)")
say("  zero-shot (shared by all fractions): " + "  ".join(f"{c} {np.mean([ZS[p][c]['all'] for p in pids_all]):.2f}"
                                                         for c in ["ensemble"] + CHILDREN))
for f in CFG["fracs"]:
    fr = ftag(f)
    pids = [p for p in pids_all if all((p, c, fr) in curves for c in CHILDREN)]
    if not pids:
        continue
    say(f"\n--- {f:.0%} of the training images ({len(pids)} pairs)")
    show = [e for e in (0, 1, 2, 5, 10, 15, 20) if e <= E]
    say(f"  {'child':<44}" + "".join(f"{'ep' + str(e):>8}" for e in show) + f"{'mean1-E':>9}{'A half':>8}{'B half':>8}")
    for c in CHILDREN:
        M = np.array([curves[(p, c, fr)] for p in pids])
        G = np.array([gfin[(p, c, fr)] for p in pids])
        say(f"  {LABEL[c]:<44}" + "".join(f"{M[:, e].mean():>8.2f}" for e in show) +
            f"{M[:, 1:].mean():>9.2f}{G[:, 0].mean():>8.2f}{G[:, 1].mean():>8.2f}")

    def fam_at(ep, label):
        val = lambda c: [curves[(p, c, fr)][ep] if ep is not None else np.mean(curves[(p, c, fr)][1:]) for p in pids]
        best_parent = [max(a, b) for a, b in zip(val("A_ft"), val("B_ft"))]
        fam = [FR.paired(val("rot65_head"), val("rand_head"), "ours - CONTROL (do A's layers matter?)"),
               FR.paired(val("rot80_head"), val("rand_head"), "rotation ramp 0.8 + head - CONTROL"),
               FR.paired(val("ramp65_head"), val("rand_head"), "ramp + head, no rotation - CONTROL"),
               FR.paired(val("naive"), val("rand_head"), "naive averaging - CONTROL"),
               FR.paired(val("rot65_head"), val("B_head"), "ours - B + head (layers beyond the head)"),
               FR.paired(val("B_head"), val("B_ft"), "B + head - B (the head alone)"),
               FR.paired(val("rand_head"), val("B_head"), "CONTROL - B + head (warm restart)")]
        fam += [FR.paired(val(c), best_parent, f"{LABEL[c]} - better fine-tuned parent")
                for c in CHILDREN if c not in ("A_ft", "B_ft")]
        fam += [FR.paired(val(c), [ZS[p]["ensemble"]["all"] for p in pids], f"{LABEL[c]} - ensemble (zero-shot)")
                for c in ("rot65_head", "rand_head", "naive")]
        FR.print_family(say, f"{f:.0%} data, {label} (accuracy points, all 200 classes)", fam)

    for ep in sorted(e for e in {1, 5, E} if e <= E):
        fam_at(ep, f"after {ep} epoch(s)" + (" (final)" if ep == E else ""))
    fam_at(None, f"mean over epochs 1-{E}")
    # A's half alone: does A's knowledge survive where relearning it is hardest?
    gA = lambda c: [gfin[(p, c, fr)][0] for p in pids]
    FR.print_family(say, f"{f:.0%} data, final accuracy on Parent A's 100 classes only",
                    [FR.paired(gA("rot65_head"), gA("rand_head"), "ours - CONTROL"),
                     FR.paired(gA("naive"), gA("rand_head"), "naive averaging - CONTROL"),
                     FR.paired(gA("A_ft"), gA("rand_head"), "Parent A fine-tuned - CONTROL")])

stem = os.path.join(OUT_DIR, "msot_lowdata")
open(stem + "_report.txt", "w").write("\n".join(report))

# %% [markdown]
# ## 5. Figure and download

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"B_ft": "#202124", "A_ft": "#80868b", "B_head": "#5f6368", "rand_head": "#9aa0a6", "rot65_head": "#1a73e8",
       "rot80_head": "#174ea6", "ramp65_head": "#d93025", "naive": "#e37400", "msot": "#188038"}
fr_done = [f for f in CFG["fracs"] if any(k[2] == ftag(f) for k in curves)]
if fr_done:
    fig, axes = plt.subplots(1, len(fr_done), figsize=(4.8 * len(fr_done), 3.8), squeeze=False)
    for ax, f in zip(axes[0], fr_done):
        fr = ftag(f)
        pids = [p for p in pids_all if all((p, c, fr) in curves for c in CHILDREN)]
        if not pids:
            continue
        for c in CHILDREN:
            M = np.array([curves[(p, c, fr)] for p in pids])
            ax.plot(range(M.shape[1]), M.mean(0), lw=2.0 if c == "rot65_head" else 1.2, color=COL[c], label=LABEL[c],
                    ls="--" if c in ("rand_head", "B_ft", "A_ft") else "-")
        e = np.mean([ZS[p]["ensemble"]["all"] for p in pids])
        ax.axhline(e, color="#188038", lw=0.8, ls=":"); ax.text(0.2, e, "ensemble (zero-shot)", fontsize=7, va="bottom", color="#188038")
        ax.set_title(f"{f:.0%} of the training images", fontsize=9)
        ax.set_xlabel("fine-tuning epoch"); ax.set_ylabel("test accuracy, all 200 classes (%)")
    axes[0][0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(stem + "_curves.png", dpi=200); plt.show()

zp = os.path.join(OUT_DIR, "msot_lowdata_results.zip")
with zipfile.ZipFile(zp, "w") as zf:
    for f in glob.glob(os.path.join(CFG["ft_dir"], "*.done")) + glob.glob(os.path.join(CFG["ft_dir"], "*.json")) + \
             [stem + "_report.txt", stem + "_curves.png"]:
        if os.path.exists(f):
            zf.write(f, os.path.relpath(f, OUT_DIR))
print("download:", zp)
