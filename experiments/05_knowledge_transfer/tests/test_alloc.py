"""Self-contained checks of the displacement matching and the stitch map (no checkpoints needed).

Run from experiments/05_knowledge_transfer/:  python -m pytest -q tests
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alloc as AL  # noqa: E402
import split_lib as SL  # noqa: E402
import vit_lib as V  # noqa: E402


def _parents():
    torch.manual_seed(0)
    A = V.build_vit_parent("A").eval()
    torch.manual_seed(1)
    B = V.build_vit_parent("B-12").eval()
    bA = [V.extract_block(b) for b in A.blocks]
    bB = [V.extract_block(b) for b in B.blocks]
    return A, B, bA, bB


def test_ramp_keeps_uniform_displacement():
    A, B, bA, bB = _parents()
    dirs = AL.slot_directions(bA, bB, V.slots_prop_split(len(bA), len(bB)), B.blocks[0].attn.num_heads)
    T, _ = AL.ramp_times(dirs, t0=0.65, t_max=0.8)
    uniform = np.full_like(T, 0.65)
    assert np.isclose(AL.total_sq(dirs, T), AL.total_sq(dirs, uniform), rtol=1e-3)
    assert (np.diff(T[:, 0]) >= -1e-9).all(), "the ramp should not decrease with depth"


def test_random_control_matches_target_displacement():
    A, B, bA, bB = _parents()
    dirs = AL.slot_directions(bA, bB, V.slots_prop_split(len(bA), len(bB)), B.blocks[0].attn.num_heads)
    T, _ = AL.ramp_times(dirs, t0=0.65, t_max=0.8)
    target = AL.total_sq(dirs, T)
    rdirs = AL.random_directions(B, bB, seed=777)
    Tr, _ = AL.ramp_times_target(rdirs, target, t_max=1.0)
    assert np.isclose(AL.total_sq(rdirs, Tr), target, rtol=1e-3)


def test_paired_bures_stitch_matches_target_covariance():
    torch.manual_seed(0)
    X = torch.randn(4000, 32)
    Y = X @ (0.3 * torch.randn(32, 32)).T + 0.5 + 0.05 * torch.randn(4000, 32)
    W, b = SL.fit_stitch(X, Y, "bures_paired")
    P = X @ W.T + b
    rel = (torch.cov(P.T) - torch.cov(Y.T)).norm() / torch.cov(Y.T).norm()
    assert rel < 1e-3, float(rel)
    assert SL.stitch_fit_error(W, b, X, Y) < 0.05
