"""
vit_lib.py (follow-up version) -- the paper's ViT settings (CIFAR-100,
Tiny-ImageNet, 13x-wide parents), training, fine-tuning, and MSOT fusion.
Extends the re-run library: dataset specs, model overrides, fine_tune(), and
the depth-plan variants used by the follow-up experiments.

* VisionTransformer / TransformerBlock / VIT_CONFIGS: verbatim from the
  paper's src/models/vitparents.py.
* Training follows the paper's Appendix (AdamW lr 1e-3, wd 5e-4, batch 128,
  cosine with linear warm-up over the first 8% of steps, label smoothing 0.1,
  grad-clip 1.0, mixed precision; 60 epochs for 6L, 100 for 12L). The paper
  says only "identical augmentation"; we use the standard CIFAR recipe
  (random crop with 4-px zero padding + horizontal flip), done on the GPU.
* Seeding reproduces the paper's protocol: the seed is set immediately before
  the model is built, so Parent A and Parent B with the SAME seed start from
  identical patch/position/CLS embeddings and identical first six blocks.
* Fusion uses the shared operator library msot_ops (the same code as the
  BERT run; verified to match the paper's phase3meso/phase4micro to 1e-6).
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import msot_ops as ops

# --------------------------------------------------------------------------- #
# Architecture -- verbatim from src/models/vitparents.py
# --------------------------------------------------------------------------- #
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True, dropout=dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout)
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.last_attn_weights = None

    def forward(self, x, need_weights=False):
        if need_weights:
            attn_out, attn_w = self.attn(x, x, x, need_weights=True, average_attn_weights=True)
            self.last_attn_weights = attn_w.detach()
        else:
            attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ff(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, depth, d_model, num_heads, ffn_dim, num_classes=100, img_size=32, patch_size=2, in_channels=3):
        super().__init__()
        self.depth = depth
        self.d_model = d_model
        assert img_size % patch_size == 0, "Image size must be divisible by patch size."
        num_patches = (img_size // patch_size) ** 2
        patch_dim = in_channels * patch_size ** 2
        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.dropout = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ffn_dim) for _ in range(depth)
        ])
        self.head = nn.Linear(d_model, num_classes)
        self.patch_size = patch_size

    def embed(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)
        x = x.contiguous().view(B, C, -1, p, p)
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(B, -1, C * p * p)
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        return self.dropout(x)

    def forward(self, x, return_blocks=False, need_weights=False):
        x = self.embed(x)          # identical computation to the original forward
        block_representations = []
        for block in self.blocks:
            x = block(x, need_weights=need_weights)
            if return_blocks:
                block_representations.append(x)
        logits = self.head(x[:, 0])
        if return_blocks:
            return logits, block_representations
        return logits


VIT_CONFIGS = {
    "A":     {"depth": 6,  "d_model": 128, "num_heads": 8,  "ffn_dim": 256},
    "B-8":   {"depth": 8,  "d_model": 128, "num_heads": 8,  "ffn_dim": 256},
    "B-10":  {"depth": 10, "d_model": 128, "num_heads": 8,  "ffn_dim": 256},
    "B-12":  {"depth": 12, "d_model": 128, "num_heads": 8,  "ffn_dim": 256},
    "B-14":  {"depth": 14, "d_model": 128, "num_heads": 8,  "ffn_dim": 256},
}


def build_vit_parent(config_id, **overrides):
    return VisionTransformer(**{**VIT_CONFIGS[config_id], **overrides})


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_seeded(config_id, seed, **overrides):
    """The paper's protocol: seed set immediately before construction."""
    set_seed(seed)
    return build_vit_parent(config_id, **overrides)


# --------------------------------------------------------------------------- #
# Data: CIFAR-100 as uint8 tensors, augmentation on the device
# --------------------------------------------------------------------------- #
MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)

DATASETS = {
    # img size, patch size (as in the paper), classes, normalisation, crop padding
    "cifar100": dict(img=32, patch=2, classes=100, mean=(0.5071, 0.4865, 0.4409),
                     std=(0.2673, 0.2564, 0.2762), pad=4),
    "tin": dict(img=64, patch=8, classes=200, mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225), pad=8),
}
WIDTHS = {   # model-size variants (overrides on VIT_CONFIGS)
    "base": {},
    "large": {"d_model": 384, "num_heads": 12, "ffn_dim": 1536},   # the paper's 13x setting
}


def model_overrides(dataset, width="base"):
    d = DATASETS[dataset]
    return {"num_classes": d["classes"], "img_size": d["img"], "patch_size": d["patch"], **WIDTHS[width]}


def prepare_cifar100(cache_path):
    """Download once and cache as {'train_x','train_y','test_x','test_y'} uint8/int64."""
    if os.path.exists(cache_path):
        return
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    try:
        import torchvision
        root = os.path.join(os.path.dirname(cache_path), "raw")
        tr = torchvision.datasets.CIFAR100(root, train=True, download=True)
        te = torchvision.datasets.CIFAR100(root, train=False, download=True)
        to_t = lambda ds: (torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(),
                           torch.tensor(ds.targets, dtype=torch.long))
        (trx, try_), (tex, tey) = to_t(tr), to_t(te)
    except Exception as e:
        print("torchvision download failed, trying Hugging Face (uoft-cs/cifar100):", e)
        from datasets import load_dataset
        def to_t(split):
            ds = load_dataset("uoft-cs/cifar100", split=split)
            x = torch.from_numpy(np.stack([np.asarray(im.convert("RGB")) for im in ds["img"]]))
            return x.permute(0, 3, 1, 2).contiguous(), torch.tensor(ds["fine_label"], dtype=torch.long)
        (trx, try_), (tex, tey) = to_t("train"), to_t("test")
    torch.save({"train_x": trx, "train_y": try_, "test_x": tex, "test_y": tey}, cache_path + ".tmp")
    os.replace(cache_path + ".tmp", cache_path)


def prepare_tinyimagenet(cache_path):
    """Tiny-ImageNet (200 classes, 64x64): 100k train, 10k labelled validation
    (the test split is unlabelled, so we evaluate on validation, as the paper)."""
    if os.path.exists(cache_path):
        return
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    try:
        from datasets import load_dataset
        def to_t(split):
            ds = load_dataset("zh-plus/tiny-imagenet", split=split)
            x = torch.from_numpy(np.stack([np.asarray(im.convert("RGB")) for im in ds["image"]]))
            return x.permute(0, 3, 1, 2).contiguous(), torch.tensor(ds["label"], dtype=torch.long)
        (trx, try_), (tex, tey) = to_t("train"), to_t("valid")
    except Exception as e:
        print("Hugging Face download failed, trying the Stanford archive:", e)
        import urllib.request, zipfile, io
        from PIL import Image
        root = os.path.join(os.path.dirname(cache_path), "raw")
        os.makedirs(root, exist_ok=True)
        zp = os.path.join(root, "tiny-imagenet-200.zip")
        if not os.path.exists(zp):
            urllib.request.urlretrieve("http://cs231n.stanford.edu/tiny-imagenet-200.zip", zp)
        z = zipfile.ZipFile(zp)
        wnids = [l.strip() for l in z.read("tiny-imagenet-200/wnids.txt").decode().splitlines()]
        cls = {w: i for i, w in enumerate(wnids)}
        img = lambda n: np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"))
        tr = [(n, cls[n.split("/")[2]]) for n in z.namelist()
              if n.startswith("tiny-imagenet-200/train/") and n.endswith(".JPEG")]
        ann = [l.split("\t") for l in z.read("tiny-imagenet-200/val/val_annotations.txt").decode().splitlines()]
        va = [(f"tiny-imagenet-200/val/images/{a[0]}", cls[a[1]]) for a in ann]
        to_t = lambda L: (torch.from_numpy(np.stack([img(n) for n, _ in L])).permute(0, 3, 1, 2).contiguous(),
                          torch.tensor([c for _, c in L], dtype=torch.long))
        (trx, try_), (tex, tey) = to_t(tr), to_t(va)
    torch.save({"train_x": trx, "train_y": try_, "test_x": tex, "test_y": tey}, cache_path + ".tmp")
    os.replace(cache_path + ".tmp", cache_path)


def synthetic_data(cache_path, dataset="cifar100", n_train=2000, n_test=500):
    """DRYRUN only: random images, so the plumbing can be tested offline."""
    sp = DATASETS[dataset]
    g = torch.Generator().manual_seed(0)
    s = sp["img"]
    d = {"train_x": torch.randint(0, 256, (n_train, 3, s, s), generator=g, dtype=torch.uint8),
         "train_y": torch.randint(0, sp["classes"], (n_train,), generator=g),
         "test_x": torch.randint(0, 256, (n_test, 3, s, s), generator=g, dtype=torch.uint8),
         "test_y": torch.randint(0, sp["classes"], (n_test,), generator=g)}
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(d, cache_path)


synthetic_cifar = synthetic_data


def load_data(cache_path, dataset="cifar100"):
    d = torch.load(cache_path)
    d["spec"] = DATASETS[dataset]
    return d


def load_cifar(cache_path):
    return load_data(cache_path, "cifar100")


def normalize(x_uint8, spec=None):
    sp = spec or DATASETS["cifar100"]
    mean = torch.tensor(sp["mean"], device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(sp["std"], device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mean) / std


def augment(x_uint8, g, spec=None):
    """RandomCrop(img, padding=pad) + RandomHorizontalFlip, on the device, with
    the randomness drawn from the CPU generator g (seeded per run)."""
    sp = spec or DATASETS["cifar100"]
    P, S = sp["pad"], sp["img"]
    B = x_uint8.shape[0]
    dev = x_uint8.device
    xp = F.pad(x_uint8, (P, P, P, P))
    oy = torch.randint(0, 2 * P + 1, (B,), generator=g).to(dev)
    ox = torch.randint(0, 2 * P + 1, (B,), generator=g).to(dev)
    flip = (torch.rand(B, generator=g) < 0.5).to(dev)
    ar = torch.arange(S, device=dev)
    rows = (oy[:, None] + ar[None, :])[:, None, :, None]
    cols = ox[:, None] + ar[None, :]
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, None, :]
    bi = torch.arange(B, device=dev)[:, None, None, None]
    ci = torch.arange(3, device=dev)[None, :, None, None]
    return xp[bi, ci, rows, cols]


# --------------------------------------------------------------------------- #
# Training and evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, data, device, bs=1000, return_preds=False):
    model.eval().to(device)
    X, Y = data["test_x"], data["test_y"]
    correct = 0
    preds = []
    for i in range(0, X.shape[0], bs):
        x = normalize(X[i:i + bs].to(device), data.get("spec"))
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            p = model(x).float().argmax(-1).cpu()
        correct += int((p == Y[i:i + bs]).sum())
        preds.append(p)
    acc = 100.0 * correct / X.shape[0]
    return (acc, torch.cat(preds)) if return_preds else acc


def _train_loop(model, data, device, epochs, lr, seed, log, bs=128, wd=5e-4, warm_frac=0.08,
                label_smoothing=0.1, clip=1.0, eval_every=10, eval_each_epoch=False, step_hook=None):
    """The paper's recipe: AdamW, cosine with linear warm-up, label smoothing,
    clipping, mixed precision. Returns the list of per-epoch test accuracies
    (None where not evaluated)."""
    spec = data.get("spec")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X = data["train_x"].to(device)
    Y = data["train_y"].to(device)
    N = X.shape[0]
    steps_per_epoch = math.ceil(N / bs)
    total = epochs * steps_per_epoch
    warm = max(1, int(warm_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    g = torch.Generator().manual_seed(seed)          # data order + augmentation
    accs = []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(N, generator=g).to(device)
        loss_sum = 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            x = normalize(augment(X[idx], g, spec), spec)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x), Y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step_hook is not None:
                step_hook(model, steps_per_epoch)
            loss_sum += float(loss.detach()) * idx.numel()
        msg = f"epoch {ep + 1}/{epochs}  loss {loss_sum / N:.4f}  {time.time() - t0:.1f}s"
        if eval_each_epoch or (ep + 1) % eval_every == 0 or ep + 1 == epochs:
            a = evaluate(model, data, device)
            accs.append(a)
            msg += f"  test acc {a:.2f}%"
        else:
            accs.append(None)
        log(msg)
    return accs


def train_parent(config_id, seed, epochs, data, device, log=print, bs=128, lr=1e-3, overrides=None):
    model = build_seeded(config_id, seed, **(overrides or {})).to(device)
    _train_loop(model, data, device, epochs, lr, seed, log, bs=bs)
    acc = evaluate(model, data, device)
    return model.cpu(), acc


def fine_tune(model, data, device, epochs=15, lr=3e-4, seed=0, log=print, bs=128, step_hook=None):
    """Fine-tune a fused child (or a parent) with the parents' recipe at lr 3e-4,
    as in the paper; returns [zero-shot acc, acc after epoch 1, ..., epoch E]."""
    model = model.to(device)
    acc0 = evaluate(model, data, device)
    accs = _train_loop(model, data, device, epochs, lr, seed, log, bs=bs, eval_each_epoch=True, step_hook=step_hook)
    return model.cpu(), [acc0] + accs


# --------------------------------------------------------------------------- #
# ViT block <-> operator dict (same layout as the BERT port)
# --------------------------------------------------------------------------- #
def extract_block(b):
    W = b.attn.in_proj_weight.detach().cpu().double()
    bb = b.attn.in_proj_bias.detach().cpu().double()
    d = W.shape[1]
    g = lambda t: t.detach().cpu().double().clone()
    return {"Wq": W[:d].clone(), "Wk": W[d:2 * d].clone(), "Wv": W[2 * d:].clone(),
            "bq": bb[:d].clone(), "bk": bb[d:2 * d].clone(), "bv": bb[2 * d:].clone(),
            "Wo": g(b.attn.out_proj.weight), "bo": g(b.attn.out_proj.bias),
            "ln1_w": g(b.ln1.weight), "ln1_b": g(b.ln1.bias),
            "W1": g(b.ff[0].weight), "b1": g(b.ff[0].bias),
            "W2": g(b.ff[3].weight), "b2": g(b.ff[3].bias),
            "ln2_w": g(b.ln2.weight), "ln2_b": g(b.ln2.bias)}


def load_block(b, blk):
    with torch.no_grad():
        dt = b.attn.in_proj_weight.dtype
        b.attn.in_proj_weight.copy_(torch.cat([blk["Wq"], blk["Wk"], blk["Wv"]]).to(dt))
        b.attn.in_proj_bias.copy_(torch.cat([blk["bq"], blk["bk"], blk["bv"]]).to(dt))
        b.attn.out_proj.weight.copy_(blk["Wo"].to(dt)); b.attn.out_proj.bias.copy_(blk["bo"].to(dt))
        b.ln1.weight.copy_(blk["ln1_w"].to(dt)); b.ln1.bias.copy_(blk["ln1_b"].to(dt))
        b.ff[0].weight.copy_(blk["W1"].to(dt)); b.ff[0].bias.copy_(blk["b1"].to(dt))
        b.ff[3].weight.copy_(blk["W2"].to(dt)); b.ff[3].bias.copy_(blk["b2"].to(dt))
        b.ln2.weight.copy_(blk["ln2_w"].to(dt)); b.ln2.bias.copy_(blk["ln2_b"].to(dt))


def msot_fuse(parent_B, blocks_A, blocks_B, slots, nhead, synthesis="bures", alignment="sinkhorn",
              eps_sink=0.02, micro_lam=0.5, matrices_only=False):
    """Same pipeline as msot_ops.msot_fuse (paper's pipeline.py), for the ViT."""
    t0 = time.time()
    stats = {}
    child = copy.deepcopy(parent_B)
    micro_rule = "bures" if synthesis == "identity_pad" else synthesis
    n_split = 0
    for s in slots:
        j = s["slot"]
        if s["split"]:
            n_split += 1
            i1, i2 = s["parents"]
            lam = s["lambda"]
            if synthesis == "identity_pad":
                short = blocks_A[i1] if lam >= 0.5 else blocks_A[i2]
            else:
                short = ops.fuse_block(blocks_A[i1], blocks_A[i2], lam, nhead, synthesis, alignment,
                                       eps_sink, stats, matrices_only)
        else:
            short = blocks_A[s["parents"][0]]
        fused = ops.fuse_block(blocks_B[j], short, micro_lam, nhead, micro_rule, alignment,
                               eps_sink, stats, matrices_only)
        load_block(child.blocks[j], fused)
    info = {"n_split_slots": n_split, "fuse_seconds": round(time.time() - t0, 2)}
    if "matched_steps" in stats:
        st = np.array(stats["matched_steps"])
        info.update(matched_step_mean=float(st.mean()), matched_clipped=int((st > 1).sum()))
    return child, info


def naive_average(parent_A, parent_B):
    """Depth-match by duplication (slot j <- A block floor(j*m/n)), then average
    every parameter 50/50 with Parent B, embeddings and head included."""
    m, n = len(parent_A.blocks), len(parent_B.blocks)
    child = copy.deepcopy(parent_B)
    sdA = parent_A.state_dict()
    with torch.no_grad():
        for name, p in child.named_parameters():
            src = name
            if name.startswith("blocks."):
                j, tail = name[len("blocks."):].split(".", 1)
                src = f"blocks.{(int(j) * m) // n}.{tail}"
            p.copy_(0.5 * p + 0.5 * sdA[src].to(p.dtype))
    return child


def relative_displacement(child, parent_B):
    num = den = 0.0
    for bc, bb in zip(child.blocks, parent_B.blocks):
        for pc, pb in zip(bc.parameters(), bb.parameters()):
            pc, pb = pc.detach().cpu().double(), pb.detach().cpu().double()
            num += float(((pc - pb) ** 2).sum())
            den += float((pb ** 2).sum())
    return (num / den) ** 0.5


# --------------------------------------------------------------------------- #
# Features for Phase I and for the residual-stream diagnostic
# --------------------------------------------------------------------------- #
@torch.no_grad()
def block_features(model, calib_x, device, spec=None):
    model.eval().to(device)
    _, reps = model(normalize(calib_x.to(device), spec), return_blocks=True)
    return [h.reshape(-1, h.shape[-1]).double().cpu() for h in reps]


@torch.no_grad()
def residual_features(model, calib_x, device, spec=None):
    model.eval().to(device)
    x = normalize(calib_x.to(device), spec)
    e = model.embed(x)
    _, reps = model(x, return_blocks=True)
    return torch.cat([e.reshape(-1, e.shape[-1]), reps[-1].reshape(-1, e.shape[-1])]).double().cpu()


def permute_residual(model, perm):
    """Function-preserving copy with residual coordinates reordered (new k = old perm[k])."""
    m = copy.deepcopy(model)
    p = torch.as_tensor(perm)
    with torch.no_grad():
        m.patch_embed.weight.copy_(m.patch_embed.weight[p]); m.patch_embed.bias.copy_(m.patch_embed.bias[p])
        m.pos_embed.copy_(m.pos_embed[..., p]); m.cls_token.copy_(m.cls_token[..., p])
        for b in m.blocks:
            b.attn.in_proj_weight.copy_(b.attn.in_proj_weight[:, p])
            b.attn.out_proj.weight.copy_(b.attn.out_proj.weight[p]); b.attn.out_proj.bias.copy_(b.attn.out_proj.bias[p])
            b.ff[0].weight.copy_(b.ff[0].weight[:, p])
            b.ff[3].weight.copy_(b.ff[3].weight[p]); b.ff[3].bias.copy_(b.ff[3].bias[p])
            for ln in (b.ln1, b.ln2):
                ln.weight.copy_(ln.weight[p]); ln.bias.copy_(ln.bias[p])
        m.head.weight.copy_(m.head.weight[:, p])
    return m


def init_sharing(config_a, seed_a, config_b, seed_b, **overrides):
    """Fraction of Parent A's parameters (embeddings + blocks) that are
    bit-identical to Parent B's counterparts AT INITIALISATION."""
    A, B = build_seeded(config_a, seed_a, **overrides), build_seeded(config_b, seed_b, **overrides)
    sa, sb = A.state_dict(), B.state_dict()
    same = tot = 0
    for k, v in sa.items():
        if k.startswith("head"):
            continue
        tot += v.numel()
        if k in sb and sb[k].shape == v.shape and torch.equal(sb[k], v):
            same += v.numel()
    return same / tot


# --------------------------------------------------------------------------- #
# Depth-plan variants (follow-up experiment 2)
# --------------------------------------------------------------------------- #
def slots_prop_split(m, n):
    """Monotone, depth-proportional correspondence that SPLITS like FGW does:
    slot j sits at position x_j = j(m-1)/(n-1) along Parent A and is synthesised
    from blocks floor(x_j) and floor(x_j)+1 with weight 1-frac(x_j) on the lower."""
    slots = []
    for j in range(n):
        x = j * (m - 1) / (n - 1)
        i = int(math.floor(x + 1e-12))
        f = x - i
        if f < 1e-9 or i >= m - 1:
            slots.append({"slot": j, "split": False, "parents": (min(i, m - 1),), "lambda": 1.0})
        else:
            slots.append({"slot": j, "split": True, "parents": (i, i + 1), "lambda": 1.0 - f})
    return slots


def slots_hard(T):
    """FGW correspondence without synthesis: each slot takes its top Parent-A block."""
    T = np.asarray(T)
    return [{"slot": j, "split": False, "parents": (int(T[:, j].argmax()),), "lambda": 1.0}
            for j in range(T.shape[1])]


def plan_rowperm(T, seed=0):
    """Same split pattern and mass profile as T, but the Parent-A blocks are
    relabelled at random: tests whether WHICH blocks FGW pairs matters."""
    T = np.asarray(T)
    perm = np.random.default_rng(seed).permutation(T.shape[0])
    return T[perm]
