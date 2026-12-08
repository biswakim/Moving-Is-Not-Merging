"""
fuse_runner.py -- shared machinery for the follow-up notebooks: resumable JSONL
logging, a one-job-per-GPU subprocess queue, the fusion child specs, and the
paired statistics (unit = parent pair, Holm within family).
"""
from __future__ import annotations

import gc
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import zlib

import numpy as np
import torch

import msot_ops as ops
import vit_lib as V

ARMS = list(ops.ALIGNMENT_ARMS)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def read_log(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def log_row(row, path):
    with open(path, "a+b") as f:
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row) + "\n").encode())


# --------------------------------------------------------------------------- #
# GPU job queue (one subprocess per job, one worker per GPU)
# --------------------------------------------------------------------------- #
def run_jobs(jobs, n_workers, use_cuda, poll=120, script="vit_train.py"):
    """jobs: list of dicts with 'name', 'args' (list of CLI args), 'done' (path)
    and 'log' (path). Finished jobs (done file present) are skipped."""
    jobs = [j for j in jobs if not os.path.exists(j["done"])]
    if not jobs:
        print("all jobs already done (cached)"); return
    print(f"running {len(jobs)} job(s) on {n_workers} worker(s)")
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    current = {}

    def worker(w):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                current.pop(w, None)
                return
            current[w] = j
            env = dict(os.environ)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if use_cuda:
                env["CUDA_VISIBLE_DEVICES"] = str(w)
            with open(j["log"], "w") as lf:
                subprocess.run([sys.executable, script] + j["args"], env=env, stdout=lf,
                               stderr=subprocess.STDOUT)

    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(n_workers)]
    for t in threads:
        t.start()
    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(poll)
        status = []
        for w, j in sorted(current.items()):
            try:
                last = [l for l in open(j["log"]).read().splitlines() if l.strip()][-1]
            except Exception:
                last = "..."
            status.append(f"[w{w}] {j['name']}: {last[:90]}")
        left = sum(1 for j in jobs if not os.path.exists(j["done"]))
        print(f"{(time.time() - t0) / 60:6.1f} min | {left} left | " + " | ".join(status), flush=True)
    for j in jobs:
        if not os.path.exists(j["done"]):
            print(f"!! {j['name']} did not finish. Log tail:\n" +
                  "\n".join(open(j["log"]).read().splitlines()[-15:]))


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def calib_batch(data, pair_id, n=32):
    g = torch.Generator().manual_seed(zlib.crc32(pair_id.encode()))
    idx = torch.randperm(data["train_x"].shape[0], generator=g)[:n]
    return data["train_x"][idx]


def step_specs():
    """The 22-child specification of the re-run (step-length control included)."""
    s = {"naive": dict(kind="naive")}
    for syn in ["bures", "euclidean", "identity_pad"]:
        for ali in ARMS:
            s[f"fac_{syn}_{ali}"] = dict(synthesis=syn, alignment=ali)
    for ali in ARMS:
        s[f"fac_euclid_matched_{ali}"] = dict(synthesis="euclid_matched", alignment=ali)
    for syn in ["bures", "euclidean", "euclid_matched"]:
        for t in (0.1, 0.25):
            s[f"tsweep_{syn}_t{t:.2f}"] = dict(synthesis=syn, alignment="none", micro_lam=1 - t)
    s["resal_bures_none"] = dict(synthesis="bures", alignment="none", resal=True)
    s["resal_euclidean_hungarian"] = dict(synthesis="euclidean", alignment="hungarian", resal=True)
    s["macro_proportional"] = dict(synthesis="bures", alignment="none", plan="proportional")
    return s


class PairContext:
    """Everything computed once per parent pair: blocks, FGW plan, residual perm."""

    def __init__(self, A, B, data, pid, device, alpha=0.4, beta=0.5, eps_fgw=0.02):
        self.A, self.B, self.data, self.pid, self.device = A, B, data, pid, device
        self.spec = data.get("spec")
        self.nhead = B.blocks[0].attn.num_heads
        self.calib = calib_batch(data, pid)
        self.blocks_A = [V.extract_block(b) for b in A.blocks]
        self.blocks_B = [V.extract_block(b) for b in B.blocks]
        self.alpha, self.beta, self.eps_fgw = alpha, beta, eps_fgw
        self._plans = {}
        self._graph = None
        self._resal = None

    def graph(self):
        if self._graph is None:
            self._graph = ops.build_graph_costs(V.block_features(self.A, self.calib, self.device, self.spec),
                                                V.block_features(self.B, self.calib, self.device, self.spec),
                                                beta=self.beta)
        return self._graph

    def plan(self, key):
        """Returns (slots, info) for a named depth plan."""
        if key not in self._plans:
            m, n = len(self.A.blocks), len(self.B.blocks)
            if key == "proportional":
                T, solver = ops.proportional_plan(m, n), "nw"
                slots = ops.compute_interpolation_weights(T)
            elif key == "prop_split":
                T, solver, slots = None, "linear-depth", V.slots_prop_split(m, n)
            else:
                M, C1, C2 = self.graph()
                if key in ("fgw", "fgw_hard", "fgw_rowperm"):
                    T, solver = ops.fgw_plan(M, C1, C2, alpha=self.alpha, epsilon=self.eps_fgw)
                elif key == "fgw_exact":
                    import ot
                    p, q = np.ones(m) / m, np.ones(n) / n
                    T, solver = np.asarray(ot.gromov.fused_gromov_wasserstein(
                        M, C1, C2, p, q, loss_fun="square_loss", alpha=self.alpha)), "exact"
                elif key in ("fgw_a0", "fgw_a1"):
                    T, solver = ops.fgw_plan(M, C1, C2, alpha=0.0 if key == "fgw_a0" else 1.0,
                                             epsilon=self.eps_fgw)
                else:
                    raise ValueError(key)
                if key == "fgw_hard":
                    slots = V.slots_hard(T)
                elif key == "fgw_rowperm":
                    T = V.plan_rowperm(T, seed=zlib.crc32(self.pid.encode()) % 2**31)
                    slots = ops.compute_interpolation_weights(T)
                else:
                    slots = ops.compute_interpolation_weights(T)
            self._plans[key] = (slots, {"solver": solver,
                                        "slots": [list(s["parents"]) + ([round(s["lambda"], 3)] if s["split"] else [])
                                                  for s in slots]})
        return self._plans[key]

    def resal_blocks(self):
        if self._resal is None:
            perm, st = ops.residual_permutation(V.residual_features(self.A, self.calib, self.device, self.spec),
                                                V.residual_features(self.B, self.calib, self.device, self.spec))
            self._resal = ([V.extract_block(b) for b in V.permute_residual(self.A, perm).blocks], st)
        return self._resal

    def build(self, sp):
        """Build one child from a spec dict; returns (child, info)."""
        if sp.get("kind") == "naive":
            return V.naive_average(self.A, self.B), {}
        slots, pinfo = self.plan(sp.get("plan", "fgw"))
        src = self.blocks_A
        extra = {}
        if sp.get("resal"):
            src, st = self.resal_blocks()
            extra.update(st)
        child, info = V.msot_fuse(self.B, src, self.blocks_B, slots, self.nhead, sp["synthesis"],
                                  sp["alignment"], 0.02, micro_lam=sp.get("micro_lam", 0.5),
                                  matrices_only=sp.get("matrices_only", False))
        return child, dict(info, **extra, plan=sp.get("plan", "fgw"), synthesis=sp["synthesis"],
                           alignment=sp["alignment"], t=round(1 - sp.get("micro_lam", 0.5), 2), **pinfo)


def run_fusion_pair(ctx, base, specs, results_path, tag=""):
    """Evaluate every not-yet-logged child of one pair zero-shot."""
    done = {r["method"] for r in read_log(results_path) if r.get("pair") == ctx.pid}
    todo = [m for m in specs if m not in done]
    if not todo:
        print(f"[{ctx.pid}] {tag} complete (cached)"); return
    _, predA = V.evaluate(ctx.A, ctx.data, ctx.device, return_preds=True)
    _, predB = V.evaluate(ctx.B, ctx.data, ctx.device, return_preds=True)
    for meth in todo:
        t0 = time.time()
        child, info = ctx.build(specs[meth])
        acc, pc = V.evaluate(child, ctx.data, ctx.device, return_preds=True)
        row = {**base, "method": meth, "acc": acc, **info,
               "agree_B": float((pc == predB).float().mean()), "agree_A": float((pc == predA).float().mean()),
               "rel_disp_from_B": V.relative_displacement(child, ctx.B), "seconds": round(time.time() - t0, 1)}
        log_row(row, results_path)
        print(f"[{ctx.pid}] {meth:<30} acc={acc:6.2f}%  ret={100 * acc / base['better']:6.1f}%  "
              f"disp={row['rel_disp_from_B']:.3f}  splits={info.get('n_split_slots', '-')}")
        del child
        gc.collect()


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def paired(a, b, label):
    from scipy import stats as sps
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    r = dict(label=label, n=n, diff=d.mean() if n else np.nan, lo=np.nan, hi=np.nan, p=np.nan,
             test="--", wins=int((d > 0).sum()))
    if n < 3 or d.std(ddof=1) == 0:
        return r
    half = sps.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    normal = sps.shapiro(d).pvalue > 0.05
    p = sps.ttest_rel(a, b).pvalue if normal else sps.wilcoxon(a, b).pvalue
    r.update(lo=d.mean() - half, hi=d.mean() + half, p=float(p), test="t" if normal else "Wilcoxon")
    return r


def holm(rows):
    idx = sorted([i for i, r in enumerate(rows) if not np.isnan(r["p"])], key=lambda i: rows[i]["p"])
    run = 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - k) * rows[i]["p"]))
        rows[i]["p_holm"] = run
    for r in rows:
        r.setdefault("p_holm", np.nan)
    return rows


def print_family(say, name, fam):
    holm(fam)
    say(f"\n  {name}  (Holm within family)")
    say(f"  {'comparison':<60}{'n':>3}{'diff':>8}{'95% CI':>18}{'wins':>7}{'test':>9}{'p':>9}{'p_holm':>9}")
    for r in fam:
        ci = f"[{r['lo']:.2f}, {r['hi']:.2f}]" if not np.isnan(r["lo"]) else "--"
        say(f"  {r['label']:<60}{r['n']:>3}{r['diff']:>8.2f}{ci:>18}{r['wins']:>4}/{r['n']:<2}{r['test']:>9}"
            f"{r['p']:>9.2g}{r['p_holm']:>9.2g}")
    return fam


def interp_at(points, x):
    """Linear interpolation of retention at displacement x from (disp, ret) points."""
    pts = sorted(points)
    return float(np.interp(x, [p[0] for p in pts], [p[1] for p in pts]))
