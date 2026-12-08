"""
msot_plus.py -- data-aware MSOT variants (one small calibration set, no training).

  1. Gaussian (activation-weighted) barycenter of each linear map
       W* = argmin_W  sum_k w_k E_{x~N(0,G_k)} ||W x - W_k x||^2
          = (sum_k w_k G~_k)^{-1} sum_k w_k G~_k W_k          (bias via [x, 1])
     G_k = second-moment matrix of the inputs parent k feeds that map
     (a Gauss-Newton / Fisher metric with identity output factor). Parent A's
     blocks are taken through the order-preserving 1-D OT depth plan and
     aligned to Parent B's hidden units (Hungarian) first.
  2. Bures activation repair: after synthesis, each LayerNorm output channel is
     moved by the 1-D Gaussian OT map onto the Wasserstein barycenter of the
     parents' channel distributions (or onto Parent B's). Folded exactly into
     the LayerNorm gain and bias, so the architecture is unchanged.
  3. Residual-stream rotation: Parent A re-expressed in Parent B's residual
     basis by orthogonal Procrustes on calibration activations (R1 = 1, so
     LayerNorm centring/scaling commute; gains approximated), or by the best
     permutation (exact).
  4. Curvature-allocated step: per-slot weights t_j chosen to minimise the
     predicted KL (second-order, i.e. Fisher) at the SAME total displacement as
     a uniform t: a fractional-knapsack solution of the quadratic model.
  5. Depth plan: the order-preserving linear-depth split (1-D OT on depth).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

import msot_ops as ops
import vit_lib as V
import rotalign as RA


# --------------------------------------------------------------------------- #
# Functional block forward (eval mode) that exposes every linear map's input
# --------------------------------------------------------------------------- #
def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    n = (x - mu) / torch.sqrt(var + eps)
    return n * w + b, n


def block_forward(blk, x, nhead, keep=False):
    """blk: dict of tensors on x's device/dtype. Returns y (and inputs)."""
    Bn, T, d = x.shape
    hd = d // nhead
    Wqkv = torch.cat([blk["Wq"], blk["Wk"], blk["Wv"]], 0)
    bqkv = torch.cat([blk["bq"], blk["bk"], blk["bv"]], 0)
    qkv = x @ Wqkv.T + bqkv
    q, k, v = qkv.split(d, -1)
    sh = lambda t: t.view(Bn, T, nhead, hd).transpose(1, 2)
    # fused attention kernel: same result as softmax(q k^T / sqrt(hd)) v without storing the
    # (B, heads, T, T) matrix, which runs out of GPU memory when training at 257 tokens
    ctx = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(1, 2).reshape(Bn, T, d)
    s1 = x + ctx @ blk["Wo"].T + blk["bo"]
    h, n1 = _ln(s1, blk["ln1_w"], blk["ln1_b"])
    z = F.gelu(h @ blk["W1"].T + blk["b1"])
    s2 = h + z @ blk["W2"].T + blk["b2"]
    y, n2 = _ln(s2, blk["ln2_w"], blk["ln2_b"])
    if keep:
        return y, {"x": x, "ctx": ctx, "h": h, "z": z, "n1": n1, "n2": n2}
    return y


def _dev(blk, device, dtype=torch.float32):
    return {k: v.to(device=device, dtype=dtype) for k, v in blk.items()}


@torch.no_grad()
def embed(model, images, device, spec):
    model.eval().to(device)
    return model.embed(V.normalize(images.to(device), spec)).float()


# --------------------------------------------------------------------------- #
# Calibration statistics
# --------------------------------------------------------------------------- #
def _aug(t):
    return torch.cat([t.reshape(-1, t.shape[-1]), torch.ones(t.numel() // t.shape[-1], 1, device=t.device)], 1)


@torch.no_grad()
def collect_stats(model, calib, device, spec, nhead, chunk=128):
    """Per block: augmented second-moment matrices of the inputs of QKV (x),
    out-proj (ctx), FFN-in (h), FFN-out (z), and per-channel mean/std of the two
    LayerNorm outputs (h, y). Also the block outputs' token features for
    Procrustes (subsampled)."""
    blocks = [_dev(V.extract_block(b), device) for b in model.blocks]
    L = len(blocks)
    G = [{k: 0.0 for k in ("x", "ctx", "h", "z")} for _ in range(L)]
    S = [{k: [0.0, 0.0] for k in ("h", "y")} for _ in range(L)]
    ntok = 0
    feats = [[] for _ in range(L + 1)]
    for i in range(0, calib.shape[0], chunk):
        x = embed(model, calib[i:i + chunk], device, spec)
        feats[0].append(x[:, ::4].reshape(-1, x.shape[-1]).double().cpu())
        ntok += x.shape[0] * x.shape[1]
        for l, blk in enumerate(blocks):
            y, a = block_forward(blk, x, nhead, keep=True)
            for k in ("x", "ctx", "h", "z"):
                A = _aug(a[k]).double()
                G[l][k] = G[l][k] + A.T @ A
            for k, t in (("h", a["h"]), ("y", y)):
                t2 = t.reshape(-1, t.shape[-1]).double()
                S[l][k][0] = S[l][k][0] + t2.sum(0)
                S[l][k][1] = S[l][k][1] + (t2 ** 2).sum(0)
            feats[l + 1].append(y[:, ::4].reshape(-1, y.shape[-1]).double().cpu())
            x = y
    out = []
    for l in range(L):
        g = {k: (G[l][k] / ntok).cpu() for k in G[l]}
        st = {}
        for k in ("h", "y"):
            mu = S[l][k][0] / ntok
            var = (S[l][k][1] / ntok - mu ** 2).clamp_min(1e-12)
            st[k] = (mu.cpu(), var.sqrt().cpu())
        out.append({"G": g, "stat": st})
    return out, [torch.cat(f) for f in feats]


# --------------------------------------------------------------------------- #
# 3. Residual rotation from activations
# --------------------------------------------------------------------------- #
def residual_rotation(feats_A, feats_B, kind="rot"):
    """Pairs embedding outputs and depth-matched block outputs (A block i <->
    B block floor((i+1) n/m) - 1), same tokens. 'rot': centred Procrustes;
    'perm': Hungarian on correlations."""
    m, n = len(feats_A) - 1, len(feats_B) - 1
    pairs = [(0, 0)] + [(i + 1, ((i + 1) * n) // m) for i in range(m)]
    XA, XB = [], []
    for a, b in pairs:
        za, zb = feats_A[a], feats_B[b]
        za = za - za.mean(0); zb = zb - zb.mean(0)
        XA.append(za.T / torch.linalg.norm(za)); XB.append(zb.T / torch.linalg.norm(zb))
    XA, XB = torch.cat(XA, 1), torch.cat(XB, 1)
    if kind == "rot":
        return RA.procrustes(XA, XB, centred=True)
    za = XA / (XA.norm(dim=1, keepdim=True) + 1e-12)
    zb = XB / (XB.norm(dim=1, keepdim=True) + 1e-12)
    return RA.best_permutation(za, zb)


# --------------------------------------------------------------------------- #
# Hidden-axis alignment that also returns the permutations
# --------------------------------------------------------------------------- #
def align_hungarian(ref, oth, nhead):
    d = ref["Wq"].shape[0]
    hd = d // nhead
    sig = lambda b: torch.stack([torch.cat([b["Wq"][h * hd:(h + 1) * hd], b["Wk"][h * hd:(h + 1) * hd],
                                            b["Wv"][h * hd:(h + 1) * hd]], 0).flatten() for h in range(nhead)])
    r, c = linear_sum_assignment(torch.cdist(sig(ref), sig(oth)).numpy() ** 2)
    hp = c[np.argsort(r)]
    idx = torch.cat([torch.arange(p * hd, (p + 1) * hd) for p in hp])
    out = dict(oth)
    for k in ("Wq", "Wk", "Wv", "bq", "bk", "bv"):
        out[k] = oth[k][idx]
    out["Wo"] = oth["Wo"][:, idx]
    r, c = linear_sum_assignment(torch.cdist(ref["W1"], oth["W1"]).numpy() ** 2)
    fp = torch.as_tensor(c[np.argsort(r)])
    out["W1"], out["b1"], out["W2"] = oth["W1"][fp], oth["b1"][fp], oth["W2"][:, fp]
    return out, idx, fp


def _perm_aug(G, p):
    p = torch.cat([torch.as_tensor(p), torch.tensor([G.shape[0] - 1])])
    return G[p][:, p]


# --------------------------------------------------------------------------- #
# 1. Gaussian (activation-weighted) barycenter of linear maps
# --------------------------------------------------------------------------- #
def _shrink(G, alpha):
    return alpha * G + (1 - alpha) * torch.diag(torch.diag(G))


def _solve(terms, alpha, ridge=1e-6):
    """terms: list of (weight w, Gram G (in+1), W_aug (out, in+1))."""
    A = sum(w * _shrink(G, alpha) for w, G, _ in terms)
    Bm = sum(w * _shrink(G, alpha) @ W.T for w, G, W in terms)
    A = A + ridge * torch.trace(A) / A.shape[0] * torch.eye(A.shape[0], dtype=A.dtype)
    return torch.linalg.solve(A, Bm).T


def gaussian_barycenter_block(sources, alpha=0.9):
    """sources: list of (weight, block dict, stats['G']) already in a common
    hidden/residual basis. Returns the fused block dict."""
    out = {}
    qkv = [(w, G["x"], torch.cat([torch.cat([b["Wq"], b["Wk"], b["Wv"]], 0),
                                   torch.cat([b["bq"], b["bk"], b["bv"]])[:, None]], 1)) for w, b, G in sources]
    W = _solve(qkv, alpha)
    d = sources[0][1]["Wq"].shape[0]
    out["Wq"], out["Wk"], out["Wv"] = W[:d, :-1], W[d:2 * d, :-1], W[2 * d:, :-1]
    out["bq"], out["bk"], out["bv"] = W[:d, -1], W[d:2 * d, -1], W[2 * d:, -1]
    for (wk, bk, gk) in (("Wo", "bo", "ctx"), ("W1", "b1", "h"), ("W2", "b2", "z")):
        W = _solve([(w, G[gk], torch.cat([b[wk], b[bk][:, None]], 1)) for w, b, G in sources], alpha)
        out[wk], out[bk] = W[:, :-1].contiguous(), W[:, -1].contiguous()
    tot = sum(w for w, _, _ in sources)
    for k in ("ln1_w", "ln1_b", "ln2_w", "ln2_b"):
        out[k] = sum(w * b[k] for w, b, _ in sources) / tot
    return out


def gb_child(B, blocks_A, blocks_B, stats_A, stats_B, slots, nhead, t=0.5, alpha=0.9):
    child = copy.deepcopy(B)
    for s in slots:
        j = s["slot"]
        srcs = [(1.0 - t, blocks_B[j], stats_B[j]["G"])]
        parts = [(s["parents"][0], s["lambda"]), (s["parents"][1], 1 - s["lambda"])] if s["split"] \
            else [(s["parents"][0], 1.0)]
        for i, w in parts:
            al, idx, fp = align_hungarian(blocks_B[j], blocks_A[i], nhead)
            G = dict(stats_A[i]["G"])
            G["ctx"] = _perm_aug(G["ctx"], idx)
            G["z"] = _perm_aug(G["z"], fp)
            srcs.append((t * w, al, G))
        V.load_block(child.blocks[j], gaussian_barycenter_block(srcs, alpha))
    return child


# --------------------------------------------------------------------------- #
# Interpolation-type children with per-slot t (for the curvature allocation)
# --------------------------------------------------------------------------- #
def fuse_per_slot(B, blocks_A, blocks_B, slots, nhead, synthesis, alignment, t_slot, only=None):
    child = copy.deepcopy(B)
    micro = "bures" if synthesis == "identity_pad" else synthesis
    for s in slots:
        j = s["slot"]
        if only is not None and j != only:
            continue
        t = t_slot[j]
        if t <= 0:
            continue
        if s["split"]:
            i1, i2 = s["parents"]
            short = ops.fuse_block(blocks_A[i1], blocks_A[i2], s["lambda"], nhead, synthesis, alignment, 0.02, {})
        else:
            short = blocks_A[s["parents"][0]]
        V.load_block(child.blocks[j], ops.fuse_block(blocks_B[j], short, 1.0 - t, nhead, micro, alignment, 0.02, {}))
    return child


@torch.no_grad()
def kl_to(model, ref_logp, images, device, spec, bs=256):
    model.eval().to(device)
    out = []
    for i in range(0, images.shape[0], bs):
        lp = F.log_softmax(model(V.normalize(images[i:i + bs].to(device), spec)).float(), -1)
        out.append(lp)
    lp = torch.cat(out)
    return float((ref_logp.exp() * (ref_logp - lp)).sum(-1).mean())


@torch.no_grad()
def logprobs(model, images, device, spec, bs=256):
    model.eval().to(device)
    return torch.cat([F.log_softmax(model(V.normalize(images[i:i + bs].to(device), spec)).float(), -1)
                      for i in range(0, images.shape[0], bs)])


def block_disp2(child, B, j):
    return sum(float(((pc.detach().double() - pb.detach().double()) ** 2).sum())
               for pc, pb in zip(child.blocks[j].cpu().parameters(), B.blocks[j].cpu().parameters()))


def curvature_allocation(B, blocks_A, blocks_B, slots, nhead, synthesis, alignment, images, device, spec,
                         t0=0.5, t_max=0.8):
    """Fractional knapsack on the second-order model: slot j fused alone at t0
    costs a_j (KL to Parent B on calibration images) and moves D_j (squared
    displacement); both scale as (t/t0)^2. Minimise sum a_j u_j subject to
    sum D_j u_j = sum D_j (same total displacement as uniform t0),
    0 <= u_j <= (t_max/t0)^2."""
    n = len(blocks_B)
    refB = logprobs(B, images, device, spec)
    a, D = np.zeros(n), np.zeros(n)
    for j in range(n):
        c = fuse_per_slot(B, blocks_A, blocks_B, slots, nhead, synthesis, alignment, [t0] * n, only=j)
        a[j] = max(kl_to(c, refB, images, device, spec), 1e-9)
        D[j] = block_disp2(c, B, j)
        del c
    cap = (t_max / t0) ** 2
    budget = D.sum()
    u = np.zeros(n)
    for j in np.argsort(a / np.maximum(D, 1e-12)):
        take = min(cap, budget / max(D[j], 1e-12))
        u[j] = take
        budget -= take * D[j]
        if budget <= 1e-12:
            break
    t = t0 * np.sqrt(u)
    return t.tolist(), {"kl_single": a.round(5).tolist(), "disp2_single": D.round(4).tolist(),
                        "t_slot": np.round(t, 3).tolist(), "kl_cv": float(a.std() / a.mean())}


# --------------------------------------------------------------------------- #
# 2. Bures (1-D Gaussian OT) repair of LayerNorm outputs, folded into LN
# --------------------------------------------------------------------------- #
@torch.no_grad()
def repair(child, calib, device, spec, nhead, targets, chunk=256):
    """targets[j] = {'h': (mu, sd), 'y': (mu, sd)} per channel. Processes the
    blocks in order on the calibration set, so each repair sees the already
    repaired inputs. LayerNorm is y = g * n + b, so moving channel c to mean
    mu*, sd sd* is g' = sign(g) sd*/sd(n), b' = mu* - g' mean(n): exact."""
    child = copy.deepcopy(child).to(device).eval()
    xs = [embed(child, calib[i:i + chunk], device, spec) for i in range(0, calib.shape[0], chunk)]
    for j, b in enumerate(child.blocks):
        for which in ("h", "y"):
            blk = _dev(V.extract_block(b), device)
            s, ss, cnt = 0.0, 0.0, 0
            for x in xs:
                _, a = block_forward(blk, x, nhead, keep=True)
                nrm = (a["n1"] if which == "h" else a["n2"]).reshape(-1, x.shape[-1]).double()
                s, ss, cnt = s + nrm.sum(0), ss + (nrm ** 2).sum(0), cnt + nrm.shape[0]
            mu_n = s / cnt
            sd_n = (ss / cnt - mu_n ** 2).clamp_min(1e-12).sqrt()
            mu_t, sd_t = (v.to(device) for v in targets[j][which])
            ln = b.ln1 if which == "h" else b.ln2
            g = ln.weight.double()
            g_new = torch.sign(g) * sd_t / sd_n
            ln.weight.copy_(g_new.to(ln.weight.dtype))
            ln.bias.copy_((mu_t - g_new * mu_n).to(ln.bias.dtype))
        blk = _dev(V.extract_block(b), device)
        xs = [block_forward(blk, x, nhead) for x in xs]
    return child.cpu()


def repair_targets(stats_A, stats_B, slots, t, use_A=True):
    """Per slot: 1-D Wasserstein barycenter of Gaussians (mean and sd blend
    linearly) of Parent B's channel and Parent A's (depth-mapped) channel."""
    out = []
    for s in slots:
        j = s["slot"]
        tg = {}
        for k in ("h", "y"):
            muB, sdB = stats_B[j]["stat"][k]
            if not use_A or t == 0:
                tg[k] = (muB, sdB)
                continue
            parts = [(s["parents"][0], s["lambda"]), (s["parents"][1], 1 - s["lambda"])] if s["split"] \
                else [(s["parents"][0], 1.0)]
            muA = sum(w * stats_A[i]["stat"][k][0] for i, w in parts)
            sdA = sum(w * stats_A[i]["stat"][k][1] for i, w in parts)
            tg[k] = ((1 - t) * muB + t * muA, (1 - t) * sdB + t * sdA)
        out.append(tg)
    return out


@torch.no_grad()
def ensemble_acc(A, B, data, device, bs=1000):
    X, Y = data["test_x"], data["test_y"]
    correct = 0
    for i in range(0, X.shape[0], bs):
        x = V.normalize(X[i:i + bs].to(device), data.get("spec"))
        p = (F.softmax(A.to(device).eval()(x).float(), -1) + F.softmax(B.to(device).eval()(x).float(), -1))
        correct += int((p.argmax(-1).cpu() == Y[i:i + bs]).sum())
    return 100.0 * correct / X.shape[0]


def depth_allocation(B, blocks_A, blocks_B, slots, nhead, synthesis, alignment, t0=0.5, t_max=0.8):
    """LiNeS-style baseline: t_j grows linearly with depth, t_j = c (j+1)/n, with c
    chosen so the total squared displacement equals uniform t0 (no curvature, no data)."""
    n = len(blocks_B)
    D = np.zeros(n)
    for j in range(n):
        c = fuse_per_slot(B, blocks_A, blocks_B, slots, nhead, synthesis, alignment, [t0] * n, only=j)
        D[j] = block_disp2(c, B, j)
        del c
    ramp = (np.arange(n) + 1) / n
    c = t0 * np.sqrt(D.sum() / max((D * ramp ** 2).sum(), 1e-12))
    t = np.minimum(c * ramp, t_max)
    return t.tolist(), {"t_slot": np.round(t, 3).tolist()}
