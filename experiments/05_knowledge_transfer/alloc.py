"""
alloc.py -- per-layer / per-matrix step allocation along the Bures paths,
compared at equal total displacement.

A child is B_j + t_{j,g} * dir_j[g], where dir_j = T(B_j, S_j; 1) - B_j is the
Bures path direction of slot j (S_j its Parent-A source under the linear-depth
split) and g ranges over parameter groups. The Bures interpolant is affine in t,
so every allocation lives on the same family; only the times differ.

  ramp     t_j proportional to depth (LiNeS-style), all groups of a layer equal
  smooth   maximise the Parent-A content brought in, sum_e sqrt(D_e) t_e (linear
           in t), at fixed predicted KL, sum_e a_e (t_e/t0)^2 (second order):
           t_e proportional to sqrt(D_e) / a_e -- strictly positive everywhere,
           unlike the all-or-nothing knapsack of msot_plus.curvature_allocation
Every allocation is rescaled so the total squared displacement equals that of
the uniform t0 (equal-displacement comparison), with t capped at t_max.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

import msot_ops as ops
import vit_lib as V
import msot_plus as MP

GROUPS = {"qkv": ("Wq", "Wk", "Wv", "bq", "bk", "bv"), "o": ("Wo", "bo"), "f1": ("W1", "b1"),
          "f2": ("W2", "b2"), "ln": ("ln1_w", "ln1_b", "ln2_w", "ln2_b")}
GN = list(GROUPS)
G_OF = {k: GN.index(g) for g, ks in GROUPS.items() for k in ks}


def slot_directions(blocks_A, blocks_B, slots, nhead, rule="bures"):
    dirs = []
    for s in slots:
        j = s["slot"]
        if s["split"]:
            i1, i2 = s["parents"]
            src = ops.fuse_block(blocks_A[i1], blocks_A[i2], s["lambda"], nhead, rule, "none", 0.02, {})
        else:
            src = blocks_A[s["parents"][0]]
        f1 = ops.fuse_block(blocks_B[j], src, 0.0, nhead, rule, "none", 0.02, {})       # micro_lam 0 -> t = 1
        dirs.append({k: f1[k] - blocks_B[j][k] for k in blocks_B[j]})
    return dirs


def child_from(B, blocks_B, dirs, T):
    """T: (n_slots, n_groups) array of transport times."""
    child = copy.deepcopy(B).cpu()
    for j, (b, bj) in enumerate(zip(child.blocks, blocks_B)):
        V.load_block(b, {k: bj[k] + float(T[j, G_OF[k]]) * dirs[j][k] for k in bj})
    return child


def sq_disp(dirs, j, g=None):
    return sum(float((v.double() ** 2).sum()) for k, v in dirs[j].items() if g is None or G_OF[k] == g)


def equal_displacement(shape, D, t0, t_max):
    """Scale c so that sum_e D_e (min(c s_e, t_max) / t0)^2 = sum_e D_e, by bisection.
    D_e is the squared displacement of entry e at t = t0."""
    shape = np.maximum(np.asarray(shape, float), 0.0)
    D = np.asarray(D, float)
    target = D.sum()
    f = lambda c: (D * (np.minimum(c * shape, t_max) / t0) ** 2).sum()
    lo, hi = 0.0, 1.0
    while f(hi) < target and hi < 1e6:
        hi *= 2
    if f(hi) < target:                       # cap binds everywhere
        return np.minimum(hi * shape, t_max)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return np.minimum(hi * shape, t_max)


def ramp_times(dirs, t0=0.5, t_max=0.8):
    n = len(dirs)
    D = np.array([sq_disp(dirs, j) * t0 ** 2 for j in range(n)])
    t = equal_displacement((np.arange(n) + 1) / n, D, t0, t_max)
    return np.repeat(t[:, None], len(GN), 1), {"t_slot": np.round(t, 3).tolist()}


def smooth_times(B, blocks_B, dirs, images, device, spec, per_group=True, t0=0.5, t_max=0.8):
    """Probe each entry (a slot, or a slot x group) alone at t0: a_e = KL(B || child_e)
    on calibration images, D_e = squared displacement. Allocate t_e ~ sqrt(D_e)/a_e."""
    n, G = len(dirs), len(GN)
    refB = MP.logprobs(B, images, device, spec)
    entries = [(j, g) for j in range(n) for g in range(G)] if per_group else [(j, None) for j in range(n)]
    a, D = [], []
    for j, g in entries:
        T = np.zeros((n, G))
        if g is None:
            T[j, :] = t0
        else:
            T[j, g] = t0
        c = child_from(B, blocks_B, dirs, T)
        a.append(max(MP.kl_to(c, refB, images, device, spec), 1e-9))
        D.append(sq_disp(dirs, j, g) * t0 ** 2)
        del c
    a, D = np.array(a), np.array(D)
    keep = D > 1e-12                      # entries that cannot move (zero direction) get t = 0
    shape = np.where(keep, np.sqrt(D) / a, 0.0)
    t = equal_displacement(shape, D, t0, t_max)
    T = np.zeros((n, G))
    for (j, g), v in zip(entries, t):
        if g is None:
            T[j, :] = v
        else:
            T[j, g] = v
    return T, {"t": np.round(T, 3).tolist(), "kl_probe": np.round(a, 5).tolist(),
               "kl_cv": float(a.std() / a.mean())}


def random_directions(B, blocks_B, seed, overrides=None, config="B-12"):
    """Control: directions toward a freshly initialised network of Parent B's
    architecture (a depth-ramped shrink-and-perturb), no Parent-A information."""
    torch.manual_seed(seed)
    R = V.build_vit_parent(config, **(overrides or {}))
    return [{k: (V.extract_block(rb)[k] - bj[k]) for k in bj} for rb, bj in zip(R.blocks, blocks_B)]


def ramp_times_target(dirs, target_sq, t_max=1.0):
    """Depth ramp whose total squared displacement equals target_sq."""
    n = len(dirs)
    D = np.array([sq_disp(dirs, j) for j in range(n)])         # squared displacement at t = 1
    shape = (np.arange(n) + 1) / n
    f = lambda c: (D * np.minimum(c * shape, t_max) ** 2).sum()
    lo, hi = 0.0, 1.0
    while f(hi) < target_sq and hi < 1e6:
        hi *= 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target_sq else (lo, mid)
    t = np.minimum(hi * shape, t_max)
    return np.repeat(t[:, None], len(GN), 1), {"t_slot": np.round(t, 3).tolist()}


def total_sq(dirs, T):
    return sum(float(((float(T[j, G_OF[k]]) * v.double()) ** 2).sum()) for j in range(len(dirs)) for k, v in dirs[j].items())


def param_delta(model_from, model_to):
    """{parameter name: model_to - model_from} for every parameter that differs."""
    pf, pt = dict(model_from.named_parameters()), dict(model_to.named_parameters())
    out = {}
    for k in pf:
        d = (pt[k].detach().cpu().float() - pf[k].detach().cpu().float())
        if float(d.abs().max()) > 0:
            out[k] = d
    return out
