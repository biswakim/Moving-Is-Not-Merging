"""
split_lib.py -- complementary-knowledge fusion: parents trained on disjoint
class halves, children evaluated on all classes.

* make_split: a fixed random half/half split of the classes (group 0 -> Parent A,
  group 1 -> Parent B).
* stitch_head: the class-stitched head. Parent A is first rotated into Parent B's
  residual basis (centred Procrustes on depth-matched activations, rotalign); the
  child's head rows for A's classes are A's rotated rows, the rows for B's classes
  stay B's. One scalar offset on A's logits is then set, label-free, so that the
  share of calibration images predicted into A's half equals A's share of the
  classes (matching the class-group marginal; no labels, no training).
* eval_groups / ensemble_groups: accuracy on all classes and on each half.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

import vit_lib as V


def make_split(n_classes, seed=2027):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_classes, generator=g)
    cls_A, cls_B = perm[: n_classes // 2].sort().values, perm[n_classes // 2:].sort().values
    group_of = torch.ones(n_classes, dtype=torch.long)
    group_of[cls_A] = 0
    return cls_A, cls_B, group_of


@torch.no_grad()
def _logits(model, X, device, spec, bs=500):
    model.eval().to(device)
    out = []
    for i in range(0, X.shape[0], bs):
        x = V.normalize(X[i:i + bs].to(device), spec)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out.append(model(x).float().cpu())
    model.cpu()
    return torch.cat(out)


def _accs(pred, y, group_of):
    ok = pred == y
    g = group_of[y]
    return {"all": 100.0 * float(ok.float().mean()),
            "A_half": 100.0 * float(ok[g == 0].float().mean()),
            "B_half": 100.0 * float(ok[g == 1].float().mean()),
            "pred_in_A": 100.0 * float((group_of[pred] == 0).float().mean())}


def eval_groups(model, data, device, group_of):
    return _accs(_logits(model, data["test_x"], device, data.get("spec")).argmax(-1), data["test_y"], group_of)


def ensemble_groups(A, B, data, device, group_of):
    pa = F.softmax(_logits(A, data["test_x"], device, data.get("spec")), -1)
    pb = F.softmax(_logits(B, data["test_x"], device, data.get("spec")), -1)
    return _accs((pa + pb).argmax(-1), data["test_y"], group_of)


def balance_offset(logits, maskA, target, iters=60):
    """beta such that the share of argmax predictions falling in A's classes, after
    adding beta to A's logits, equals target (monotone in beta: bisection)."""
    frac = lambda b: float((maskA[(logits + b * maskA.float()).argmax(-1)]).float().mean())
    lo, hi = -50.0, 50.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if frac(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def stitch_head(child, A_rot, cls_A, calib, device, spec):
    """Copy of child whose head rows for cls_A come from A_rot (Parent A already in
    Parent B's residual basis), with the label-free balancing offset."""
    c = copy.deepcopy(child).cpu()
    with torch.no_grad():
        c.head.weight[cls_A] = A_rot.head.weight[cls_A].detach().cpu().to(c.head.weight.dtype)
        c.head.bias[cls_A] = A_rot.head.bias[cls_A].detach().cpu().to(c.head.bias.dtype)
        maskA = torch.zeros(c.head.weight.shape[0], dtype=torch.bool)
        maskA[cls_A] = True
        beta = balance_offset(_logits(c, calib, device, spec), maskA, len(cls_A) / len(maskA))
        c.head.bias[cls_A] += beta
    return c, beta


# --------------------------------------------------------------------------- #
# Stitching: keep each parent's layers intact, join them with one linear map
# --------------------------------------------------------------------------- #
import torch.nn as nn


class StitchedNet(nn.Module):
    """Parent B's embedding and first k blocks form a shared trunk. Branch B: B's
    remaining blocks and head. Branch A: a linear stitch (d x d) into Parent A's
    blocks j..m-1 and A's head. combine='routed': A's logits for A's classes (+ one
    offset beta), B's logits for B's classes; 'probsum': log(p_A + p_B)."""

    def __init__(self, B, A, k, j, cls_A, combine="routed"):
        super().__init__()
        self.B = copy.deepcopy(B).cpu()
        self.A_blocks = nn.ModuleList([copy.deepcopy(b).cpu() for b in A.blocks[j:]])
        self.A_head = copy.deepcopy(A.head).cpu()
        d = B.head.weight.shape[1]
        self.stitch = nn.Linear(d, d)
        with torch.no_grad():
            self.stitch.weight.copy_(torch.eye(d)); self.stitch.bias.zero_()
        mask = torch.zeros(B.head.weight.shape[0], dtype=torch.bool)
        mask[cls_A] = True
        self.register_buffer("maskA", mask)
        self.beta = nn.Parameter(torch.zeros(()))
        self.k, self.j, self.combine = k, j, combine

    def n_blocks(self):
        return len(self.B.blocks) + len(self.A_blocks)

    def forward(self, x):
        h = self.B.embed(x)
        for b in self.B.blocks[:self.k]:
            h = b(h)
        hb = h
        for b in self.B.blocks[self.k:]:
            hb = b(hb)
        lb = self.B.head(hb[:, 0])
        ha = self.stitch(h)
        for b in self.A_blocks:
            ha = b(ha)
        la = self.A_head(ha[:, 0])
        if self.combine == "routed":
            return torch.where(self.maskA, la + self.beta, lb)
        return torch.logsumexp(torch.stack([F.log_softmax(la.float(), -1), F.log_softmax(lb.float(), -1)]), 0)


def fit_stitch(X, Y, kind, ridge=1e-3):
    """Linear map y ~ W x + b from paired token features X (B, N x d) to Y (A, N x d).
    bures: Gaussian OT map between the two feature distributions (unpaired, closed form);
    bures_paired: pushes B's feature Gaussian exactly onto A's, choosing the rotation by the pairing;
    procrustes: scaled orthogonal map (paired); lstsq: ridge least squares (paired);
    identity: W = I, b = 0."""
    X, Y = X.double(), Y.double()
    d = X.shape[1]
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    if kind == "identity":
        return torch.eye(d), torch.zeros(d)
    if kind == "lstsq":
        G = Xc.T @ Xc / len(X)
        W = torch.linalg.solve(G + ridge * torch.trace(G) / d * torch.eye(d, dtype=G.dtype), Xc.T @ Yc / len(X)).T
    elif kind == "procrustes":
        U, S, Vh = torch.linalg.svd(Yc.T @ Xc)
        R = U @ Vh
        W = (S.sum() / (Xc ** 2).sum()) * R
    elif kind == "bures":
        def msqrt(M, inv=False):
            e, V_ = torch.linalg.eigh((M + M.T) / 2)
            e = e.clamp_min(1e-10 * e.max())
            return (V_ * (e ** (-0.5 if inv else 0.5))) @ V_.T
        Sx = Xc.T @ Xc / len(X); Sy = Yc.T @ Yc / len(Y)
        Sx = Sx + 1e-6 * torch.trace(Sx) / d * torch.eye(d, dtype=Sx.dtype)
        rx, rxi = msqrt(Sx), msqrt(Sx, inv=True)
        W = rxi @ msqrt(rx @ Sy @ rx) @ rxi
    elif kind == "bures_paired":
        # the map that pushes B's feature Gaussian exactly onto A's (as the Bures map does) and,
        # among all such maps, best respects the pairing: whiten, rotate (Procrustes), colour
        def msqrt(M, inv=False):
            e, V_ = torch.linalg.eigh((M + M.T) / 2)
            e = e.clamp_min(1e-10 * e.max())
            return (V_ * (e ** (-0.5 if inv else 0.5))) @ V_.T
        Sx = Xc.T @ Xc / len(X); Sy = Yc.T @ Yc / len(Y)
        Sx = Sx + 1e-6 * torch.trace(Sx) / d * torch.eye(d, dtype=Sx.dtype)
        Sy = Sy + 1e-6 * torch.trace(Sy) / d * torch.eye(d, dtype=Sy.dtype)
        rxi, ry, ryi = msqrt(Sx, inv=True), msqrt(Sy), msqrt(Sy, inv=True)
        U, _, Vh = torch.linalg.svd((Yc @ ryi).T @ (Xc @ rxi))
        W = ry @ (U @ Vh) @ rxi
    else:
        raise ValueError(kind)
    return W.float(), (my - W @ mx).float()


def stitch_fit_error(W, b, X, Y):
    """Held-out relative error ||W x + b - y||^2 / ||y - mean y||^2 (1 - R^2)."""
    P = X.float() @ W.T + b
    return float(((P - Y.float()) ** 2).sum() / ((Y.float() - Y.float().mean(0)) ** 2).sum())


def make_stitched(B, A, k, j, cls_A, W, b, calib, device, spec, combine="routed"):
    m = StitchedNet(B, A, k, j, cls_A, combine)
    with torch.no_grad():
        m.stitch.weight.copy_(W); m.stitch.bias.copy_(b)
    if combine == "routed":
        with torch.no_grad():
            m.beta.zero_()
            beta = balance_offset(_logits(m, calib, device, spec), m.maskA, float(m.maskA.float().mean()))
            m.beta.fill_(beta)
    return m
