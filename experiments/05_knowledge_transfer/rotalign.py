"""
rotalign.py -- weight-only (data-free) alignment of the residual stream.

Bures synthesis forms covariances over the residual (feature) axis, and the
paper's Prop. 2 says the operator is well behaved only under two-sided
alignment. The micro-scale alignment fixes the hidden (row) axis only, so the
two parents' residual bases are never matched. Here Parent A is expressed in
Parent B's residual basis by an orthogonal map R estimated FROM WEIGHTS ONLY:

  anchors   input/output layers whose other axis is shared by both parents:
            patch embedding (pixel space), position embeddings (patch index),
            CLS token, classifier head (class index), final LayerNorm.
  Procrustes  R = argmin_{R in O(d), R 1 = 1} ||R X_A - X_B||_F   (closed form)
  perm        the best permutation instead of a rotation (exact for LayerNorm)
  +cov      refine R on the rotation group so that block Gram matrices
            (the second-order structure Bures consumes) also match:
            min ||R X_A - X_B||^2 + lam * mean_j ||R G_A(i(j)) R^T - G_B(j)||^2

The constraint R 1 = 1 makes LayerNorm's centring and scaling commute with R
exactly; only its per-coordinate gain is approximated (diag of R diag(g) R^T).

Data is used only by the *reference* arms (activation-based permutation /
rotation) and by the diagnostics, never by the weight-only arms.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _d(t):
    return t.detach().cpu().double()


# --------------------------------------------------------------------------- #
# Applying R: express a ViT in another residual basis
# --------------------------------------------------------------------------- #
def rotate_residual(model, R):
    """Copy of `model` with residual-stream vectors x mapped to R x.
    Exact for permutation matrices; for general R with R1 = 1 only the
    LayerNorm gains are approximated."""
    m = copy.deepcopy(model)
    R = torch.as_tensor(R, dtype=torch.float64)
    R2 = R * R
    with torch.no_grad():
        def put(p, v):
            p.copy_(v.to(p.dtype))
        put(m.patch_embed.weight, R @ _d(m.patch_embed.weight))
        put(m.patch_embed.bias, R @ _d(m.patch_embed.bias))
        put(m.pos_embed, _d(m.pos_embed) @ R.T)
        put(m.cls_token, _d(m.cls_token) @ R.T)
        for b in m.blocks:
            put(b.attn.in_proj_weight, _d(b.attn.in_proj_weight) @ R.T)
            put(b.attn.out_proj.weight, R @ _d(b.attn.out_proj.weight))
            put(b.attn.out_proj.bias, R @ _d(b.attn.out_proj.bias))
            put(b.ff[0].weight, _d(b.ff[0].weight) @ R.T)
            put(b.ff[3].weight, R @ _d(b.ff[3].weight))
            put(b.ff[3].bias, R @ _d(b.ff[3].bias))
            for ln in (b.ln1, b.ln2):
                put(ln.weight, R2 @ _d(ln.weight))
                put(ln.bias, R @ _d(ln.bias))
        put(m.head.weight, _d(m.head.weight) @ R.T)
    return m


def perm_matrix(perm):
    """perm as in vit_lib.permute_residual (new k = old perm[k]) -> R."""
    d = len(perm)
    R = np.zeros((d, d))
    R[np.arange(d), np.asarray(perm)] = 1.0
    return R


# --------------------------------------------------------------------------- #
# Weight-only statistics
# --------------------------------------------------------------------------- #
def anchors(model, parts=("patch", "pos", "cls", "head", "final_ln")):
    """(d x K) matrix: columns are anchor vectors living in the residual space,
    each block scaled to unit Frobenius norm so no single anchor dominates."""
    cols = []
    def add(M):
        M = M / (torch.linalg.norm(M) + 1e-12)
        cols.append(M)
    if "patch" in parts:
        add(torch.cat([_d(model.patch_embed.weight), _d(model.patch_embed.bias)[:, None]], 1))
    if "pos" in parts:
        add(_d(model.pos_embed)[0, 1:].T)
    if "cls" in parts:
        add(_d(model.cls_token)[0].T + _d(model.pos_embed)[0, :1].T)
    if "head" in parts:
        add(_d(model.head.weight).T)
    if "final_ln" in parts:
        ln = model.blocks[-1].ln2
        add(torch.stack([_d(ln.weight), _d(ln.bias)], 1))
    return torch.cat(cols, 1)


def block_grams(model):
    """Per-block (d x d) Gram matrix of every matrix touching the residual
    stream: readers W^T W (QKV, FFN-in), writers W W^T (attn-out, FFN-out).
    Invariant to the hidden-axis permutations the micro scale deals with."""
    out = []
    for b in model.blocks:
        Wqkv, Wo = _d(b.attn.in_proj_weight), _d(b.attn.out_proj.weight)
        W1, W2 = _d(b.ff[0].weight), _d(b.ff[3].weight)
        G = Wqkv.T @ Wqkv + W1.T @ W1 + Wo @ Wo.T + W2 @ W2.T
        out.append(G / torch.trace(G))
    return out


# --------------------------------------------------------------------------- #
# Solvers
# --------------------------------------------------------------------------- #
def _centre_basis(d):
    """Orthonormal basis Q (d x d-1) of the complement of the ones vector."""
    M = np.eye(d) - np.ones((d, d)) / d
    U, S, _ = np.linalg.svd(M)
    return torch.as_tensor(U[:, :d - 1])


def _lift(Rt, Q):
    d = Q.shape[0]
    return Q @ Rt @ Q.T + torch.ones(d, d, dtype=Q.dtype) / d


def procrustes(XA, XB, centred=True):
    """argmin_{R orthogonal (and R1 = 1 if centred)} ||R XA - XB||_F."""
    XA, XB = torch.as_tensor(XA, dtype=torch.float64), torch.as_tensor(XB, dtype=torch.float64)
    if not centred:
        U, _, Vh = torch.linalg.svd(XB @ XA.T)
        return U @ Vh
    Q = _centre_basis(XA.shape[0])
    U, _, Vh = torch.linalg.svd((Q.T @ XB) @ (Q.T @ XA).T)
    return _lift(U @ Vh, Q)


def best_permutation(XA, XB):
    """Permutation P maximising <P XA, XB> (Hungarian)."""
    C = (torch.as_tensor(XB) @ torch.as_tensor(XA).T).numpy()          # C[k, l] = <XB_k, XA_l>
    r, c = linear_sum_assignment(-C)
    P = np.zeros_like(C)
    P[r, c] = 1.0
    return torch.as_tensor(P)


def depth_map(m, n):
    return [(j * m) // n for j in range(n)]


def refine_with_grams(R0, XA, XB, GA, GB, lam=1.0, steps=300, lr=0.01):
    """Gradient descent on {R orthogonal, R1 = 1}: R = lift(R0~ expm(S - S^T)).
    Matches anchors and, through the proportional depth map, the block Grams."""
    d = XA.shape[0]
    Q = _centre_basis(d)
    R0t = (Q.T @ torch.as_tensor(R0, dtype=torch.float64) @ Q).clone()
    U, _, Vh = torch.linalg.svd(R0t)                                    # re-orthogonalise
    R0t = U @ Vh
    S = torch.zeros(d - 1, d - 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([S], lr=lr)
    mp = depth_map(len(GA), len(GB))
    nXB = float((XB ** 2).sum())
    nGB = [float((g ** 2).sum()) for g in GB]

    def losses(R):
        la = ((R @ XA - XB) ** 2).sum() / nXB
        lg = sum(((R @ GA[mp[j]] @ R.T - GB[j]) ** 2).sum() / nGB[j] for j in range(len(GB))) / len(GB)
        return la, lg

    with torch.no_grad():
        a0, g0 = losses(_lift(R0t, Q))
    for _ in range(steps):
        R = _lift(R0t @ torch.linalg.matrix_exp(S - S.T), Q)
        la, lg = losses(R)
        opt.zero_grad()
        (la + lam * lg).backward()
        opt.step()
    with torch.no_grad():
        R = _lift(R0t @ torch.linalg.matrix_exp(S - S.T), Q)
        a1, g1 = losses(R)
    return R.detach(), {"anchor_loss_before": float(a0), "anchor_loss_after": float(a1),
                        "gram_loss_before": float(g0), "gram_loss_after": float(g1)}


def gram_loss(R, GA, GB):
    mp = depth_map(len(GA), len(GB))
    return float(sum(((R @ GA[mp[j]] @ R.T - GB[j]) ** 2).sum() / (GB[j] ** 2).sum()
                     for j in range(len(GB))) / len(GB))


# --------------------------------------------------------------------------- #
# Reference (data) solvers and diagnostics -- not used by weight-only arms
# --------------------------------------------------------------------------- #
def data_procrustes(ZA, ZB, centred=True):
    """Rotation matching residual activations of the same tokens: min ||R za - zb||."""
    za = (ZA - ZA.mean(0)) / (ZA.std(0) + 1e-8)
    zb = (ZB - ZB.mean(0)) / (ZB.std(0) + 1e-8)
    return procrustes(za.T, zb.T, centred=centred)


def alignment_score(R, ZA, ZB):
    """Mean per-coordinate correlation between B's residual activations and A's
    activations mapped by R (1 = perfect correspondence, ~0 = none)."""
    R = torch.as_tensor(R, dtype=torch.float64)
    za = ZA @ R.T
    za = (za - za.mean(0)) / (za.std(0) + 1e-8)
    zb = (ZB - ZB.mean(0)) / (ZB.std(0) + 1e-8)
    return float((za * zb).mean(0).mean())


def orthogonality_error(R):
    R = torch.as_tensor(R, dtype=torch.float64)
    return float(torch.linalg.norm(R.T @ R - torch.eye(R.shape[0], dtype=R.dtype)))
