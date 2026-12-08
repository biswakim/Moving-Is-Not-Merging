"""
msot_ops.py -- the MSOT fusion operators (shared by the BERT and ViT experiments;
identical to msot_bert.py). Verified against the paper's phase3meso/phase4micro
on ViT blocks: max relative difference 1.7e-6 (float32 rounding).

Originally written as msot_bert.py -- the MSOT fusion operators ported to HuggingFace BERT.

Phases II-IV are a line-by-line port of the code behind the paper
(src/fusion/phase2macro.py, phase3meso.py, phase4micro.py, pipeline.py):

  * Bures map: POT empirical_bures_wasserstein_mapping, absolute ridge
    reg=1e-3, float64, applied once:  W = (1-t) Wr + t T(Wr),  t = 1 - lam.
    Guard: a matrix with fewer rows than d+2 falls back to the Euclidean blend
    (in BERT this is exactly the square attention-output projection).
  * Alignment arms: 'sinkhorn' = Hungarian heads + Sinkhorn FFN (the proposed
    configuration), 'hungarian' = Hungarian everywhere, 'none' = no alignment.
  * Child = deep copy of Parent B (keeps B's embeddings and MLM head); every
    slot j is fused as T_BW(B_j, S_j; t=1/2), where S_j is either the single
    matched Parent-A block or a block synthesised from two Parent-A blocks with
    lam taken from the depth plan.
  * identity_pad: no meso synthesis -- reuse the dominant Parent-A block, then
    micro-fuse with Bures (as in the paper's code).

Phase I (graph construction) could not be recovered and is RECONSTRUCTED from
the paper's text: node cost M_ij = 1 - linearCKA(H^A_i, H^B_j); adjacency
A = beta * chain + (1 - beta) * within-model CKA.

BERT mapping: the attention projections are packed as one (3d, d) matrix
[Wq; Wk; Wv], the same layout as nn.MultiheadAttention.in_proj_weight in the
paper's ViT, so they are interpolated jointly (3d >= d+2 -> Bures applies).
FFN up-projection (4d, d) -> Bures; FFN down-projection (d, 4d) is transposed
first (its permuted units index columns) -> Bures; attention output (d, d) ->
guard -> Euclidean; biases and LayerNorms -> linear.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import ot
import torch
from scipy.optimize import linear_sum_assignment

BURES_REG = 1e-3
SINKHORN_DEVICE = "cpu"          # set to "cuda" by the driver when a GPU works

SYNTHESIS_RULES = ("bures", "euclidean", "identity_pad", "euclid_matched")
ALIGNMENT_ARMS = ("sinkhorn", "hungarian", "none")


# --------------------------------------------------------------------------- #
# BertLayer  <->  dict of float64 tensors
# --------------------------------------------------------------------------- #
def _param_map(layer):
    a = layer.attention
    return {
        "Wq": a.self.query.weight, "bq": a.self.query.bias,
        "Wk": a.self.key.weight, "bk": a.self.key.bias,
        "Wv": a.self.value.weight, "bv": a.self.value.bias,
        "Wo": a.output.dense.weight, "bo": a.output.dense.bias,
        "ln1_w": a.output.LayerNorm.weight, "ln1_b": a.output.LayerNorm.bias,
        "W1": layer.intermediate.dense.weight, "b1": layer.intermediate.dense.bias,
        "W2": layer.output.dense.weight, "b2": layer.output.dense.bias,
        "ln2_w": layer.output.LayerNorm.weight, "ln2_b": layer.output.LayerNorm.bias,
    }


def extract_block(layer):
    return {k: p.detach().cpu().double().clone() for k, p in _param_map(layer).items()}


def load_block(layer, blk):
    with torch.no_grad():
        for k, p in _param_map(layer).items():
            p.copy_(blk[k].to(device=p.device, dtype=p.dtype))


def layers_of(model):
    return model.bert.encoder.layer


# --------------------------------------------------------------------------- #
# Interpolation rules (B1 axis)
# --------------------------------------------------------------------------- #
def bures_interp(Wr, Wo, lam, reg=BURES_REG):
    """T_BW(Wr, Wo; t = 1 - lam), rows = samples. Returns (W, bures_applied)."""
    t = 1.0 - lam
    R = Wr.numpy()
    O = Wo.numpy()
    n, d = R.shape
    if n < d + 2:
        return torch.from_numpy((1 - t) * R + t * O), False
    try:
        A, b = ot.gaussian.empirical_bures_wasserstein_mapping(R, O, reg=reg)
        pushed = R @ A.T + b
        out = (1 - t) * R + t * pushed
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("non-finite Bures map")
        return torch.from_numpy(out), True
    except Exception:
        return torch.from_numpy((1 - t) * R + t * O), False


def interpolate(Wr, Wo, lam, rule, stats=None):
    """
    'euclidean'      lam*Wr + (1-lam)*Wo
    'bures'          Bures-Wasserstein displacement interpolation
    'euclid_matched' CONTROL: Euclidean blend toward Wo, with the step chosen so
                     ||W - Wr||_F equals the Bures arm's displacement. Separates
                     "Bures moves the right way" from "Bures moves less".
    """
    if rule == "euclidean":
        return lam * Wr + (1.0 - lam) * Wo
    Wb, applied = bures_interp(Wr, Wo, lam)
    if rule == "bures":
        if stats is not None:
            stats["bures_calls"] = stats.get("bures_calls", 0) + int(applied)
        return Wb
    if rule == "euclid_matched":
        if not applied:                       # guard case: identical to Bures arm
            return Wb
        full = torch.linalg.norm(Wo - Wr)
        s = float(torch.linalg.norm(Wb - Wr) / (full + 1e-12))
        if stats is not None:
            stats.setdefault("matched_steps", []).append(s)
        s = min(s, 1.0)
        return Wr + s * (Wo - Wr)
    raise ValueError(f"unknown interpolation rule {rule!r}")


# --------------------------------------------------------------------------- #
# Micro alignment (C1 axis)
# --------------------------------------------------------------------------- #
def _sinkhorn_plan(cost, reg):
    """Port of sinkhorn_neuron_alignment: cost is (n_target, n_source)."""
    n_t, n_s = cost.shape
    dev = SINKHORN_DEVICE
    M = torch.as_tensor(cost, dtype=torch.float64, device=dev)
    M = M / (M.max() + 1e-9)
    a = torch.full((n_t,), 1.0 / n_t, dtype=torch.float64, device=dev)
    b = torch.full((n_s,), 1.0 / n_s, dtype=torch.float64, device=dev)
    P = ot.sinkhorn(a, b, M, reg, warn=False)
    return (P * n_s).cpu()


def align_heads(ref, oth, nhead, method, reg=0.02):
    """Port of align_attention_heads_to_reference. Q, K, V and Wo's input
    columns move together; returns a new dict (other entries shared)."""
    if method == "none":
        return dict(oth)
    d = ref["Wq"].shape[0]
    hd = d // nhead

    def sig(blk):
        rows = []
        for h in range(nhead):
            sl = slice(h * hd, (h + 1) * hd)
            rows.append(torch.cat([blk["Wq"][sl], blk["Wk"][sl], blk["Wv"][sl]], 0).flatten())
        return torch.stack(rows).numpy()

    cost = ot.dist(sig(ref), sig(oth), metric="sqeuclidean")
    out = dict(oth)
    if method == "hungarian":
        r, c = linear_sum_assignment(cost)
        perm = c[np.argsort(r)]
        idx = torch.cat([torch.arange(p * hd, (p + 1) * hd) for p in perm])
        for k in ("Wq", "Wk", "Wv", "bq", "bk", "bv"):
            out[k] = oth[k][idx]
        out["Wo"] = oth["Wo"][:, idx]
    elif method == "sinkhorn":
        Mc = cost / (cost.max() + 1e-9)
        u = np.ones(nhead) / nhead
        P = torch.tensor(ot.sinkhorn(u, u, Mc, reg, warn=False) * nhead, dtype=torch.float64)
        S = torch.kron(P, torch.eye(hd, dtype=torch.float64))
        for k in ("Wq", "Wk", "Wv", "bq", "bk", "bv"):
            out[k] = S @ oth[k]
        out["Wo"] = oth["Wo"] @ S.T
    else:
        raise ValueError(method)
    return out


def align_ffn(ref, oth, method, reg=0.02):
    """Port of align_ffn_to_reference (cost from W1 rows only)."""
    if method == "none":
        return dict(oth)
    out = dict(oth)
    if method == "sinkhorn":
        cost = ot.dist(ref["W1"].numpy(), oth["W1"].numpy(), metric="sqeuclidean")
        P = _sinkhorn_plan(cost, reg)
        out["W1"] = P @ oth["W1"]
        out["b1"] = P @ oth["b1"]
        out["W2"] = oth["W2"] @ P.T
    elif method == "hungarian":
        cost = ot.dist(ref["W1"].numpy(), oth["W1"].numpy(), metric="sqeuclidean")
        r, c = linear_sum_assignment(cost)
        perm = torch.as_tensor(c[np.argsort(r)])
        out["W1"] = oth["W1"][perm]
        out["b1"] = oth["b1"][perm]
        out["W2"] = oth["W2"][:, perm]
    else:
        raise ValueError(method)
    return out


HEAD_METHOD = {"sinkhorn": "hungarian", "hungarian": "hungarian", "none": "none"}


def fuse_block(ref, oth, lam, nhead, synthesis="bures", alignment="sinkhorn",
               eps=0.02, stats=None, matrices_only=False):
    """Port of fuse_blocks_ot for a BERT block given as a dict.
    matrices_only (diagnostic): biases and LayerNorms are taken from `ref`
    instead of being interpolated, isolating the weight matrices' effect."""
    o = align_heads(ref, oth, nhead, HEAD_METHOD[alignment], reg=eps)
    o = align_ffn(ref, o, alignment, reg=eps)
    lin = lambda k: lam * ref[k] + (1.0 - lam) * o[k]
    d = ref["Wq"].shape[0]
    out = {}
    qkv_r = torch.cat([ref["Wq"], ref["Wk"], ref["Wv"]], 0)
    qkv_o = torch.cat([o["Wq"], o["Wk"], o["Wv"]], 0)
    qkv = interpolate(qkv_r, qkv_o, lam, synthesis, stats)
    out["Wq"], out["Wk"], out["Wv"] = qkv[:d], qkv[d:2 * d], qkv[2 * d:]
    out["Wo"] = interpolate(ref["Wo"], o["Wo"], lam, synthesis, stats)   # (d,d) -> guard
    out["W1"] = interpolate(ref["W1"], o["W1"], lam, synthesis, stats)
    out["W2"] = interpolate(ref["W2"].T.contiguous(), o["W2"].T.contiguous(),
                            lam, synthesis, stats).T.contiguous()
    for k in ("bq", "bk", "bv", "bo", "b1", "b2", "ln1_w", "ln1_b", "ln2_w", "ln2_b"):
        out[k] = ref[k].clone() if matrices_only else lin(k)
    return out


# --------------------------------------------------------------------------- #
# Phase I (reconstructed) and Phase II (port)
# --------------------------------------------------------------------------- #
def linear_cka(X, Y):
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    hsic = torch.linalg.norm(Y.T @ X) ** 2
    return float(hsic / (torch.linalg.norm(X.T @ X) * torch.linalg.norm(Y.T @ Y) + 1e-12))


def build_graph_costs(feats_A, feats_B, beta=0.5):
    """feats_*: list of (N, d) block-output token features on the SAME tokens."""
    m, n = len(feats_A), len(feats_B)
    M = np.array([[1.0 - linear_cka(feats_A[i], feats_B[j]) for j in range(n)] for i in range(m)])

    def adjacency(feats):
        L = len(feats)
        chain = np.zeros((L, L))
        for i in range(L - 1):
            chain[i, i + 1] = chain[i + 1, i] = 1.0
        func = np.array([[linear_cka(feats[i], feats[k]) for k in range(L)] for i in range(L)])
        return beta * chain + (1 - beta) * func

    return M, adjacency(feats_A), adjacency(feats_B)


def fgw_plan(M, C1, C2, alpha=0.4, epsilon=0.02):
    """Port of macro_scale_fgw_alignment, taking the cost matrix directly."""
    m, n = M.shape
    p, q = np.ones(m) / m, np.ones(n) / n
    solver = "entropic"
    try:
        T = ot.gromov.entropic_fused_gromov_wasserstein(
            M, C1, C2, p, q, loss_fun="square_loss", epsilon=epsilon, alpha=alpha)
        T = np.asarray(T)
        if not np.all(np.isfinite(T)) or T.sum() < 1e-6:
            raise RuntimeError("degenerate entropic plan")
    except Exception:
        solver = "exact"
        T = np.asarray(ot.gromov.fused_gromov_wasserstein(
            M, C1, C2, p, q, loss_fun="square_loss", alpha=alpha))
    return T, solver


def proportional_plan(m, n):
    """Monotone (north-west corner) plan between uniform marginals: depth-
    proportional slot assignment, no data needed. Integer arithmetic."""
    a = [n] * m
    b = [m] * n
    T = np.zeros((m, n))
    i = j = 0
    while i < m and j < n:
        x = min(a[i], b[j])
        T[i, j] += x
        a[i] -= x
        b[j] -= x
        if a[i] == 0:
            i += 1
        if b[j] == 0:
            j += 1
    return T / (m * n)


def compute_interpolation_weights(T, mass_threshold=0.01):
    """Port of compute_interpolation_weights (relative threshold, top-2 rows,
    lam = weight on the lower-indexed row)."""
    T = np.asarray(T)
    slots = []
    for j in range(T.shape[1]):
        col = T[:, j]
        active = np.nonzero(col > mass_threshold * col.sum())[0]
        if active.size == 0:
            active = np.array([int(col.argmax())])
        if active.size == 1:
            slots.append({"slot": j, "split": False, "parents": (int(active[0]),), "lambda": 1.0})
            continue
        vals = col[active]
        top = np.argsort(-vals, kind="stable")[:2]
        (i1, v1), (i2, v2) = sorted([(int(active[t]), vals[t]) for t in top])
        slots.append({"slot": j, "split": True, "parents": (i1, i2),
                      "lambda": float(v1 / (v1 + v2))})
    return slots


# --------------------------------------------------------------------------- #
# Full pipeline and baselines
# --------------------------------------------------------------------------- #
def msot_fuse(parent_B, blocks_A, blocks_B, slots, nhead, synthesis="bures",
              alignment="sinkhorn", eps_sink=0.02, micro_lam=0.5, matrices_only=False):
    """micro_lam: weight on Parent B in the micro step (paper: 0.5, i.e. t=1/2).
    Values > 0.5 (diagnostic t-sweep) keep the child closer to Parent B."""
    assert synthesis in SYNTHESIS_RULES and alignment in ALIGNMENT_ARMS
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
                short = fuse_block(blocks_A[i1], blocks_A[i2], lam, nhead,
                                   synthesis, alignment, eps_sink, stats, matrices_only)
        else:
            short = blocks_A[s["parents"][0]]
        fused = fuse_block(blocks_B[j], short, micro_lam, nhead, micro_rule, alignment,
                           eps_sink, stats, matrices_only)
        load_block(layers_of(child)[j], fused)
    info = {"n_split_slots": n_split, "fuse_seconds": round(time.time() - t0, 2),
            "bures_calls": stats.get("bures_calls")}
    if "matched_steps" in stats:
        st = np.array(stats["matched_steps"])
        info.update(matched_step_mean=float(st.mean()), matched_step_max=float(st.max()),
                    matched_clipped=int((st > 1).sum()))
    return child, info


def naive_average(parent_A, parent_B):
    """Depth-match by duplication (slot j <- A block floor(j*m/n)), then average
    every parameter 50/50 with Parent B, embeddings and MLM head included."""
    m, n = len(layers_of(parent_A)), len(layers_of(parent_B))
    child = copy.deepcopy(parent_B)
    sdA = parent_A.state_dict()
    pref = "bert.encoder.layer."
    with torch.no_grad():
        for name, p in child.named_parameters():      # tied params listed once
            src = name
            if name.startswith(pref):
                rest = name[len(pref):]
                j, tail = rest.split(".", 1)
                src = f"{pref}{(int(j) * m) // n}.{tail}"
            p.copy_(0.5 * p + 0.5 * sdA[src].to(p.dtype))
    return child


def relative_displacement(child, parent_B):
    """||theta_child - theta_B|| / ||theta_B|| over encoder layers."""
    num = den = 0.0
    for lc, lb in zip(layers_of(child), layers_of(parent_B)):
        for pc, pb in zip(lc.parameters(), lb.parameters()):
            num += float(((pc.detach().cpu().double() - pb.detach().cpu().double()) ** 2).sum())
            den += float((pb.detach().cpu().double() ** 2).sum())
    return (num / den) ** 0.5


# --------------------------------------------------------------------------- #
# Diagnostic: residual-stream (feature-axis) alignment
# --------------------------------------------------------------------------- #
def residual_permutation(feats_A, feats_B):
    """Match Parent A's residual-stream coordinates to Parent B's by Hungarian
    assignment on activation correlations (same tokens through both models).
    feats_*: (N, d) residual-stream activations. Returns perm with
    A-coordinate perm[k] <-> B-coordinate k, plus match statistics.

    Why a permutation and not a rotation: post-LN BERT applies elementwise
    LayerNorm gains/biases to the residual stream, which is equivariant to
    coordinate permutations but not to general rotations."""
    za = (feats_A - feats_A.mean(0)) / (feats_A.std(0) + 1e-8)
    zb = (feats_B - feats_B.mean(0)) / (feats_B.std(0) + 1e-8)
    C = (za.T @ zb / za.shape[0]).numpy()                      # (d_A, d_B)
    r, c = linear_sum_assignment(-C)                          # maximise correlation
    perm = np.empty(C.shape[1], dtype=np.int64)
    perm[c] = r
    matched = C[perm, np.arange(C.shape[1])]
    return perm, {"res_corr_mean": float(matched.mean()),
                  "res_corr_median": float(np.median(matched)),
                  "res_corr_identity_mean": float(np.mean(np.diag(C))),
                  "res_perm_fixed_points": int((perm == np.arange(len(perm))).sum())}


def permute_residual(model, perm):
    """Function-preserving copy of a BertForMaskedLM with its residual-stream
    coordinates reordered: new coordinate k = old coordinate perm[k]."""
    m = copy.deepcopy(model)
    p = torch.as_tensor(perm)
    with torch.no_grad():
        emb = m.bert.embeddings
        for e in (emb.word_embeddings, emb.position_embeddings, emb.token_type_embeddings):
            e.weight.copy_(e.weight[:, p])          # tied MLM decoder follows word embeddings
        emb.LayerNorm.weight.copy_(emb.LayerNorm.weight[p])
        emb.LayerNorm.bias.copy_(emb.LayerNorm.bias[p])
        for layer in layers_of(m):
            a = layer.attention
            for lin in (a.self.query, a.self.key, a.self.value, layer.intermediate.dense):
                lin.weight.copy_(lin.weight[:, p])                  # residual = input axis
            for lin in (a.output.dense, layer.output.dense):
                lin.weight.copy_(lin.weight[p])                     # residual = output axis
                lin.bias.copy_(lin.bias[p])
            for ln in (a.output.LayerNorm, layer.output.LayerNorm):
                ln.weight.copy_(ln.weight[p]); ln.bias.copy_(ln.bias[p])
        t = m.cls.predictions.transform
        t.dense.weight.copy_(t.dense.weight[p][:, p])   # output side must match permuted decoder
        t.dense.bias.copy_(t.dense.bias[p])
        t.LayerNorm.weight.copy_(t.LayerNorm.weight[p]); t.LayerNorm.bias.copy_(t.LayerNorm.bias[p])
    return m


# --------------------------------------------------------------------------- #
# Tier 0: Propositions 1-2 checked on real pretrained weights
# --------------------------------------------------------------------------- #
def invariance_checks(blk_B, blk_A, nhead, seed=0):
    """Numerical checks of Eq. (invariance) on one real Parent-B / Parent-A block pair."""
    g = torch.Generator().manual_seed(seed)
    R = blk_B["W1"]
    O = blk_A["W1"]
    n, d = R.shape
    base, _ = bures_interp(R, O, 0.5)
    scale = float(base.abs().max())
    res = {}
    perm = torch.randperm(n, generator=g)
    res["row_perm_rel_err"] = float((bures_interp(R, O[perm], 0.5)[0] - base).abs().max()) / scale
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    two_sided, _ = bures_interp(R @ Q, O @ Q, 0.5)
    res["feature_Q_two_sided_rel_err"] = float((two_sided - base @ Q).abs().max()) / scale
    one_sided, _ = bures_interp(R, O @ Q, 0.5)
    res["feature_Q_one_sided_rel_change"] = float((one_sided - base).abs().max()) / scale
    cost = ot.dist(R.numpy(), O.numpy())
    P = _sinkhorn_plan(cost, 0.02)
    mixed, _ = bures_interp(R, P @ O, 0.5)
    res["sinkhorn_mix_rel_change"] = float((mixed - base).abs().max()) / scale
    # functional check: Hungarian vs no alignment through the full block operator
    fh = fuse_block(blk_B, blk_A, 0.5, nhead, "bures", "hungarian")
    fn = fuse_block(blk_B, blk_A, 0.5, nhead, "bures", "none")
    diffs = {k: float((fh[k] - fn[k]).abs().max()) for k in fh}
    res["hung_vs_none_bures_matrices_maxdiff"] = max(diffs[k] for k in ("Wq", "Wk", "Wv", "W1", "W2"))
    res["hung_vs_none_open_channels_maxdiff"] = max(diffs[k] for k in ("Wo", "bq", "bk", "bv", "b1"))
    fe_h = fuse_block(blk_B, blk_A, 0.5, nhead, "euclidean", "hungarian")
    fe_n = fuse_block(blk_B, blk_A, 0.5, nhead, "euclidean", "none")
    res["hung_vs_none_euclid_matrices_maxdiff"] = max(
        float((fe_h[k] - fe_n[k]).abs().max()) for k in ("Wq", "Wk", "Wv", "W1", "W2"))
    return res
