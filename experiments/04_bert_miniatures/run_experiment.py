# %% [markdown]
# ## 1. Configuration

# %%
import os, json, gc, time, shutil, math
import numpy as np
import torch
import torch.nn.functional as F
import importlib
import msot_bert as mb
mb = importlib.reload(mb)    # pick up a re-written msot_bert.py without restarting the kernel

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"        # 1 pair, small eval: ~3 min sanity run
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"      # offline pipeline check: random-init models, no downloads

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("msot_out")
CFG = dict(
    widths=[128, 256, 512, 768],
    depth_pairs=[(4, 6), (8, 12), (2, 10)],   # disjoint within a width -> 12 independent parent pairs
    n_eval_seqs=1024, seq_len=128, n_calib_seqs=32, mask_prob=0.15, data_seed=0,
    alpha=0.4, beta=0.5, eps_fgw=0.02, eps_sink=0.02,   # the paper's pipeline defaults
    min_parent_acc=0.10,      # gate: a parent below this has a broken MLM head -> pair skipped
    eval_batch=64,
    delete_hf_cache_after_pair=True,
    results_path=os.path.join(OUT_DIR, "msot_bert_results.jsonl"),
)
if QUICK:
    CFG.update(widths=[128], depth_pairs=[(4, 6)], n_eval_seqs=128,
               results_path=os.path.join(OUT_DIR, "msot_bert_QUICK.jsonl"))
if DRYRUN:
    CFG.update(widths=[128, 256], depth_pairs=[(2, 3), (4, 6)], n_eval_seqs=64, n_calib_seqs=8,
               seq_len=32, min_parent_acc=0.0,
               results_path=os.path.join(OUT_DIR, "msot_bert_DRYRUN.jsonl"))
os.makedirs(OUT_DIR, exist_ok=True)

# Resuming in a new Kaggle session: attach the previous run's output as an input
# dataset and the JSONL found there is copied in, so finished pairs are skipped.
if not os.path.exists(CFG["results_path"]) and os.path.isdir("/kaggle/input"):
    import glob
    prev = glob.glob(f"/kaggle/input/**/{os.path.basename(CFG['results_path'])}", recursive=True)
    if prev:
        shutil.copy(prev[0], CFG["results_path"])
        print("resuming from", prev[0])


def model_name(L, H):
    return f"google/bert_uncased_L-{L}_H-{H}_A-{H // 64}"


ARMS = list(mb.ALIGNMENT_ARMS)


def method_specs():
    """Every child built per parent pair, in run order (headline cells first)."""
    s = {"naive": dict(kind="naive")}
    for syn in ["bures", "euclidean", "identity_pad"]:
        for ali in ARMS:
            s[f"fac_{syn}_{ali}"] = dict(kind="msot", plan="fgw", synthesis=syn, alignment=ali)
    # --- diagnostics (added after the first Kaggle run collapsed) ---
    for syn in ["bures", "euclidean"]:
        for ali in ["none", "hungarian"]:          # A's residual stream permuted onto B's first
            s[f"resal_{syn}_{ali}"] = dict(kind="msot", plan="fgw", synthesis=syn, alignment=ali,
                                           resal=True)
    for syn in ["bures", "euclidean"]:
        for t in (0.1, 0.25):                      # smaller step toward A in the micro fusion
            s[f"tsweep_{syn}_t{t:.2f}"] = dict(kind="msot", plan="fgw", synthesis=syn,
                                               alignment="none", micro_lam=1 - t)
        s[f"abl_{syn}_matonly"] = dict(kind="msot", plan="fgw", synthesis=syn, alignment="none",
                                       matrices_only=True)   # B's biases + LayerNorms kept
    for plan in ["proportional", "fgw_a0", "fgw_a1"]:
        s[f"macro_{plan}"] = dict(kind="msot", plan=plan, synthesis="bures", alignment="none")
    for ali in ARMS:
        s[f"fac_euclid_matched_{ali}"] = dict(kind="msot", plan="fgw", synthesis="euclid_matched",
                                              alignment=ali)
    return s


print(f"OUT_DIR={OUT_DIR}  QUICK={QUICK}  DRYRUN={DRYRUN}")
print(f"{len(CFG['widths']) * len(CFG['depth_pairs'])} parent pairs x {len(method_specs())} children")

# %% [markdown]
# ## 2. Device, data and evaluation

# %%
def pick_device():
    if torch.cuda.is_available():
        try:
            x = torch.randn(256, 256, device="cuda")
            float((x @ x).sum())
            print("GPU:", torch.cuda.get_device_name(0))
            return "cuda"
        except Exception as e:      # e.g. P100 (sm_60) with a PyTorch build that dropped it
            print("CUDA visible but unusable -> CPU. Switch the accelerator to 'GPU T4 x2'.", e)
    return "cpu"


DEVICE = pick_device()
mb.SINKHORN_DEVICE = DEVICE


class _StubTok:                       # DRYRUN only
    cls_token_id, sep_token_id, mask_token_id, vocab_size = 101, 102, 103, 1400


def get_tokenizer():
    if DRYRUN:
        return _StubTok()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name(12, 768))   # all 24 miniatures share this vocab


def load_wikitext(split):
    from datasets import load_dataset
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()        # silence "sequence longer than 512" while tokenising
    tried = []
    for name, conf in [("Salesforce/wikitext", "wikitext-103-raw-v1"),
                       ("wikitext", "wikitext-103-raw-v1"),
                       ("Salesforce/wikitext", "wikitext-2-raw-v1")]:
        try:
            ds = load_dataset(name, conf, split=split)
            lines = [t for t in ds["text"] if t.strip() and not t.strip().startswith("=")]
            return lines, f"{name}:{conf}:{split}"
        except Exception as e:
            tried.append(f"{name}/{conf}: {type(e).__name__}")
    raise RuntimeError("Could not load WikiText (is Internet enabled?): " + "; ".join(tried))


def make_sequences(tok, lines, n_seqs, seq_len, seed):
    body = seq_len - 2
    ids = []
    for k in range(0, len(lines), 2000):
        for e in tok(lines[k:k + 2000], add_special_tokens=False)["input_ids"]:
            ids.extend(e)
    n_avail = len(ids) // body
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(n_avail, size=min(n_seqs, n_avail), replace=False))
    seqs = [[tok.cls_token_id] + ids[k * body:(k + 1) * body] + [tok.sep_token_id] for k in pick]
    return torch.tensor(seqs, dtype=torch.long)


def mask_sequences(seqs, tok, p, seed):
    """Fixed masks shared by every model: 15% of non-special tokens -> [MASK]."""
    g = torch.Generator().manual_seed(seed)
    special = (seqs == tok.cls_token_id) | (seqs == tok.sep_token_id)
    mask = (torch.rand(seqs.shape, generator=g) < p) & ~special
    inputs = seqs.clone()
    inputs[mask] = tok.mask_token_id
    return {"inputs": inputs, "mask": mask, "labels": seqs[mask]}


TOK = get_tokenizer()
if DRYRUN:
    _g = torch.Generator().manual_seed(0)
    def _synth(n):
        x = torch.randint(1000, TOK.vocab_size, (n, CFG["seq_len"]), generator=_g)
        x[:, 0], x[:, -1] = TOK.cls_token_id, TOK.sep_token_id
        return x
    eval_seqs, calib_seqs = _synth(CFG["n_eval_seqs"]), _synth(CFG["n_calib_seqs"])
    DATA_SRC = "synthetic (DRYRUN)"
else:
    test_lines, DATA_SRC = load_wikitext("test")
    val_lines, _ = load_wikitext("validation")
    eval_seqs = make_sequences(TOK, test_lines, CFG["n_eval_seqs"], CFG["seq_len"], CFG["data_seed"])
    calib_seqs = make_sequences(TOK, val_lines, CFG["n_calib_seqs"], CFG["seq_len"], CFG["data_seed"] + 1)
EVAL = mask_sequences(eval_seqs, TOK, CFG["mask_prob"], CFG["data_seed"])
print(f"data={DATA_SRC}  eval: {tuple(eval_seqs.shape)} ({int(EVAL['mask'].sum())} masked tokens)"
      f"  calib: {tuple(calib_seqs.shape)}")


@torch.no_grad()
def evaluate(model, data=EVAL, device=DEVICE, bs=None):
    """Masked-token accuracy and cross-entropy on the fixed masks; logits are
    computed only at masked positions. Returns (metrics, argmax predictions)."""
    bs = bs or CFG["eval_batch"]
    model.eval().to(device)
    correct = total = 0
    loss_sum = 0.0
    preds = []
    for i in range(0, data["inputs"].shape[0], bs):
        x = data["inputs"][i:i + bs].to(device)
        m = data["mask"][i:i + bs].to(device)
        y = eval_seqs[i:i + bs].to(device)[m]
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            h = model.bert(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
            logits = model.cls(h[m]).float()
        loss_sum += float(F.cross_entropy(logits, y, reduction="sum"))
        p = logits.argmax(-1)
        correct += int((p == y).sum())
        total += y.numel()
        preds.append(p.cpu())
    model.to("cpu")
    return {"acc": correct / total, "loss": loss_sum / total}, torch.cat(preds)


@torch.no_grad()
def residual_features(model, device=DEVICE):
    """Residual-stream activations (embedding output and final layer) on the
    calibration tokens, stacked as rows -- used to match A's coordinates to B's."""
    model.eval().to(device)
    x = calib_seqs.to(device)
    hs = model.bert(input_ids=x, attention_mask=torch.ones_like(x),
                    output_hidden_states=True).hidden_states
    f = torch.cat([hs[0].reshape(-1, hs[0].shape[-1]), hs[-1].reshape(-1, hs[-1].shape[-1])])
    model.to("cpu")
    return f.double().cpu()


@torch.no_grad()
def block_features(model, device=DEVICE):
    """Phase I input: each block's output on the calibration tokens."""
    model.eval().to(device)
    x = calib_seqs.to(device)
    hs = model.bert(input_ids=x, attention_mask=torch.ones_like(x),
                    output_hidden_states=True).hidden_states[1:]
    feats = [h.reshape(-1, h.shape[-1]).double().cpu() for h in hs]
    model.to("cpu")
    return feats

# %% [markdown]
# ## 3. Loading parents, logging, and the per-pair runner

# %%
def load_parent(name):
    if DRYRUN:     # random init with the named shape -- pipeline check only, no downloads
        import zlib
        from transformers import BertConfig, BertForMaskedLM
        L, H = int(name.split("_L-")[1].split("_")[0]), int(name.split("_H-")[1].split("_")[0])
        torch.manual_seed(zlib.crc32(name.encode()))
        cfg = BertConfig(vocab_size=TOK.vocab_size, hidden_size=H, num_hidden_layers=L,
                         num_attention_heads=H // 64, intermediate_size=4 * H)
        return BertForMaskedLM(cfg).eval(), []
    from transformers import BertForMaskedLM
    model, info = BertForMaskedLM.from_pretrained(name, output_loading_info=True)
    missing = [k for k in info.get("missing_keys", [])
               if k.startswith("cls.") and "decoder" not in k]      # decoder is tied to embeddings
    if missing:
        print(f"  WARNING {name}: MLM-head weights missing from checkpoint: {missing}")
    return model.eval(), missing


def purge_hf_cache(name):
    try:
        from huggingface_hub import constants
        shutil.rmtree(os.path.join(constants.HF_HUB_CACHE, "models--" + name.replace("/", "--")),
                      ignore_errors=True)
    except Exception:
        pass


def read_log(path=None):
    path = path or CFG["results_path"]
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:      # half-written last line after a crash
                    pass
    return rows


def log_row(row, path=None):
    path = path or CFG["results_path"]
    with open(path, "a+b") as f:          # repair a half-written last line from a crash
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row) + "\n").encode())


def run_pair(H, La, Lb):
    pid = f"H{H}_L{La}vsL{Lb}"
    done = {r["method"] for r in read_log() if r.get("pair") == pid}
    if "SKIPPED" in done:
        print(f"[{pid}] previously skipped by the parent gate"); return
    specs = method_specs()
    todo = [m for m in specs if m not in done]
    if not todo and "tier0" in done:
        print(f"[{pid}] complete (cached)"); return

    t_pair = time.time()
    nA, nB = model_name(La, H), model_name(Lb, H)
    A, missA = load_parent(nA)
    B, missB = load_parent(nB)
    assert A.config.vocab_size == B.config.vocab_size == TOK.vocab_size, "vocabularies differ"
    nhead = B.config.num_attention_heads
    rA, predA = evaluate(A)
    rB, predB = evaluate(B)
    base = dict(pair=pid, H=H, La=La, Lb=Lb, gap=Lb - La, nhead=nhead,
                acc_A=rA["acc"], acc_B=rB["acc"], better=max(rA["acc"], rB["acc"], 1e-9),
                n_params_A=sum(p.numel() for p in A.parameters()),
                n_params_B=sum(p.numel() for p in B.parameters()), data=DATA_SRC)
    print(f"[{pid}] parents  A(L{La})={rA['acc']:.4f}  B(L{Lb})={rB['acc']:.4f}  "
          f"({base['n_params_B'] / 1e6:.1f}M params)")
    for tag, r, miss in (("parent_A", rA, missA), ("parent_B", rB, missB)):
        if tag not in done:
            log_row({**base, "method": tag, **r, "missing_head_keys": miss})
    if min(rA["acc"], rB["acc"]) < CFG["min_parent_acc"]:
        print(f"[{pid}] SKIPPED: a parent is below min_parent_acc (broken MLM head?)")
        log_row({**base, "method": "SKIPPED"}); return

    blocks_A = [mb.extract_block(l) for l in mb.layers_of(A)]
    blocks_B = [mb.extract_block(l) for l in mb.layers_of(B)]

    if "tier0" not in done:
        chk = mb.invariance_checks(blocks_B[0], blocks_A[0], nhead)
        log_row({**base, "method": "tier0", **chk})
        print(f"[{pid}] tier0  row-perm err {chk['row_perm_rel_err']:.1e} | 2-sided Q err "
              f"{chk['feature_Q_two_sided_rel_err']:.1e} | 1-sided Q change "
              f"{chk['feature_Q_one_sided_rel_change']:.1e} | Bures matrices hung-vs-none "
              f"{chk['hung_vs_none_bures_matrices_maxdiff']:.1e}")

    plans = {}
    def get_plan(key):
        if key not in plans:
            if key == "proportional":
                plans[key] = (mb.proportional_plan(La, Lb), "proportional")
            else:
                if "graph" not in plans:
                    plans["graph"] = mb.build_graph_costs(block_features(A), block_features(B),
                                                          beta=CFG["beta"])
                M, C1, C2 = plans["graph"]
                alpha = {"fgw": CFG["alpha"], "fgw_a0": 0.0, "fgw_a1": 1.0}[key]
                plans[key] = mb.fgw_plan(M, C1, C2, alpha=alpha, epsilon=CFG["eps_fgw"])
        return plans[key]

    resal = {}
    def get_resal_blocks():
        if not resal:
            perm, st = mb.residual_permutation(residual_features(A), residual_features(B))
            A_res = mb.permute_residual(A, perm)
            r_chk, p_chk = evaluate(A_res)
            st["resal_A_acc_check"] = r_chk["acc"]          # must equal acc_A (function preserved)
            st["resal_A_pred_agreement"] = float((p_chk == predA).float().mean())
            resal["blocks"] = [mb.extract_block(l) for l in mb.layers_of(A_res)]
            resal["stats"] = st
            print(f"[{pid}] residual alignment: matched corr {st['res_corr_mean']:.3f} "
                  f"(identity {st['res_corr_identity_mean']:.3f}); permuted A acc "
                  f"{r_chk['acc']:.4f} vs {rA['acc']:.4f}")
            del A_res
        return resal["blocks"], resal["stats"]

    for meth in todo:
        sp = specs[meth]
        t0 = time.time()
        extra = {}
        if sp["kind"] == "naive":
            child = mb.naive_average(A, B)
        else:
            T, solver = get_plan(sp["plan"])
            slots = mb.compute_interpolation_weights(T)
            src_blocks, res_stats = (get_resal_blocks() if sp.get("resal") else (blocks_A, {}))
            child, info = mb.msot_fuse(B, src_blocks, blocks_B, slots, nhead, sp["synthesis"],
                                       sp["alignment"], CFG["eps_sink"],
                                       micro_lam=sp.get("micro_lam", 0.5),
                                       matrices_only=sp.get("matrices_only", False))
            extra = dict(info, **res_stats, plan=sp["plan"], solver=solver, synthesis=sp["synthesis"],
                         alignment=sp["alignment"],
                         slots=[list(s["parents"]) + ([round(s["lambda"], 3)] if s["split"] else [])
                                for s in slots])
        r, pc = evaluate(child)
        row = {**base, "method": meth, **r, **extra,
               "agree_B": float((pc == predB).float().mean()),
               "agree_A": float((pc == predA).float().mean()),
               "rel_disp_from_B": mb.relative_displacement(child, B),
               "seconds": round(time.time() - t0, 1)}
        log_row(row)
        print(f"[{pid}] {meth:<28} acc={r['acc']:.4f}  ret={100 * r['acc'] / base['better']:6.1f}%"
              f"  agreeB={row['agree_B']:.3f}  disp={row['rel_disp_from_B']:.3f}  ({row['seconds']}s)")
        del child
        gc.collect()

    del A, B, blocks_A, blocks_B
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    if CFG["delete_hf_cache_after_pair"] and not DRYRUN:
        purge_hf_cache(nA); purge_hf_cache(nB)
    print(f"[{pid}] done in {(time.time() - t_pair) / 60:.1f} min\n")

# %% [markdown]
# ## 4. Run (resumable: re-running skips everything already in the JSONL)

# %%
t_all = time.time()
for H in CFG["widths"]:
    for La, Lb in CFG["depth_pairs"]:
        try:
            run_pair(H, La, Lb)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"!! pair H{H}_L{La}vsL{Lb} failed: {e} -- continuing; re-run this cell to retry")
print(f"total {(time.time() - t_all) / 60:.1f} min -> {CFG['results_path']}")

# %% [markdown]
# ## 5. Analysis: paired tests with the parent pair as the unit, Holm within family

# %%
from scipy import stats as sps


def paired(a, b, label, raw_a=None, raw_b=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    out = dict(label=label, n=n, mean_a=a.mean() if n else np.nan, mean_b=b.mean() if n else np.nan,
               diff=d.mean() if n else np.nan, lo=np.nan, hi=np.nan, dz=np.nan, p=np.nan, test="--")
    if raw_a is not None:
        out["diff_pts"] = 100 * float(np.mean(np.asarray(raw_a) - np.asarray(raw_b)))
    if n < 3:
        return out
    sd = d.std(ddof=1)
    if sd == 0:
        out.update(p=1.0 if d.mean() == 0 else 0.0, test="const", lo=d.mean(), hi=d.mean())
        return out
    half = sps.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    normal = sps.shapiro(d).pvalue > 0.05
    p = sps.ttest_rel(a, b).pvalue if normal else sps.wilcoxon(a, b).pvalue
    out.update(lo=d.mean() - half, hi=d.mean() + half, dz=d.mean() / sd, p=float(p),
               test="t" if normal else "Wilcoxon")
    return out


def holm(rows):
    idx = [i for i, r in enumerate(rows) if not np.isnan(r["p"])]
    order = sorted(idx, key=lambda i: rows[i]["p"])
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * rows[i]["p"]))
        rows[i]["p_holm"] = running
    for r in rows:
        r.setdefault("p_holm", np.nan)
    return rows


def analyze(path=None, save=True):
    rows = read_log(path)
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    tier0 = [r for r in rows if r["method"] == "tier0"]
    skipped = sorted({r["pair"] for r in rows if r["method"] == "SKIPPED"})
    res = [r for r in rows if r["method"] not in ("tier0", "SKIPPED") and r["pair"] not in skipped]
    if not res:
        say("no results yet"); return
    table = {}            # (pair, method) -> row
    for r in res:
        table[(r["pair"], r["method"])] = r
    pairs = sorted({r["pair"] for r in res}, key=lambda p: (int(p[1:].split("_")[0]), p))
    ret = lambda p, m: 100 * table[(p, m)]["acc"] / table[(p, m)]["better"]

    def vec(m):
        ps = [p for p in pairs if (p, m) in table]
        return ps, [ret(p, m) for p in ps]

    def common(*ms):
        return [p for p in pairs if all((p, m) in table for m in ms)]

    def pooled(syn, ps):
        return [np.mean([ret(p, f"fac_{syn}_{a}") for a in ARMS]) for p in ps]

    def pooled_raw(syn, ps):
        return [np.mean([table[(p, f"fac_{syn}_{a}")]["acc"] for a in ARMS]) for p in ps]

    say("=" * 92)
    say(f"MSOT on pretrained BERT -- {len(pairs)} parent pairs, data: {res[0].get('data')}")
    if skipped:
        say(f"skipped by parent gate: {skipped}")
    say("=" * 92)
    say("Tier 0 -- Propositions 1-2 on real pretrained weights (max over pairs)")
    if tier0:
        for k in ["row_perm_rel_err", "feature_Q_two_sided_rel_err", "feature_Q_one_sided_rel_change",
                  "sinkhorn_mix_rel_change", "hung_vs_none_bures_matrices_maxdiff",
                  "hung_vs_none_open_channels_maxdiff", "hung_vs_none_euclid_matrices_maxdiff"]:
            v = [r[k] for r in tier0]
            say(f"  {k:<40} max {max(v):.2e}   min {min(v):.2e}")
        say("  expected: first two and the Bures hung-vs-none row ~1e-15; the others clearly non-zero")

    say("\nParents (masked-token accuracy)")
    for p in pairs:
        r = table.get((p, "parent_B")) or table.get((p, "parent_A"))
        say(f"  {p:<16} A={r['acc_A']:.4f}  B={r['acc_B']:.4f}  ({r['n_params_A'] / 1e6:.1f}M / "
            f"{r['n_params_B'] / 1e6:.1f}M params)")

    say("\nRetention = child accuracy / better parent's accuracy (%); mean +- sd over pairs")
    say(f"{'method':<30}{'n':>3}{'retention':>18}{'acc':>10}{'agree_B':>10}{'disp_B':>9}")
    order = ["parent_A", "parent_B", "naive"] + [m for m in method_specs() if m != "naive"]
    for m in order:
        ps, v = vec(m)
        if not v:
            continue
        acc = [table[(p, m)]["acc"] for p in ps]
        ag = [table[(p, m)].get("agree_B", np.nan) for p in ps]
        dp = [table[(p, m)].get("rel_disp_from_B", np.nan) for p in ps]
        sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
        say(f"{m:<30}{len(v):>3}{np.mean(v):>11.2f} +-{sd:5.2f}{np.mean(acc):>10.4f}"
            f"{np.nanmean(ag) if m.startswith(('fac', 'macro', 'naive')) else float('nan'):>10.3f}"
            f"{np.nanmean(dp) if m.startswith(('fac', 'macro', 'naive')) else float('nan'):>9.3f}")

    say("\nFactorial grid (retention %, mean +- sd over pairs)")
    say(f"{'':<16}" + "".join(f"{a:>18}" for a in ARMS))
    for syn in ["bures", "euclidean", "identity_pad", "euclid_matched"]:
        cells = []
        for a in ARMS:
            _, v = vec(f"fac_{syn}_{a}")
            cells.append(f"{np.mean(v):.2f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}" if v else "--")
        say(f"{syn:<16}" + "".join(f"{c:>18}" for c in cells))

    families = {}
    ps = common(*[f"fac_{s}_{a}" for s in ("bures", "euclidean") for a in ARMS])
    fam = [paired(pooled("bures", ps), pooled("euclidean", ps), "Bures - Euclidean (pooled over arms)",
                  pooled_raw("bures", ps), pooled_raw("euclidean", ps))]
    for a in ARMS:
        q = common(f"fac_bures_{a}", f"fac_euclidean_{a}")
        fam.append(paired([ret(p, f"fac_bures_{a}") for p in q], [ret(p, f"fac_euclidean_{a}") for p in q],
                          f"Bures - Euclidean ({a})"))
    families["Interpolation rule"] = fam

    fam = []
    ps = common(*[f"fac_{s}_{a}" for s in ("bures", "euclid_matched") for a in ARMS])
    fam.append(paired(pooled("bures", ps), pooled("euclid_matched", ps),
                      "Bures - matched-displacement Euclidean", pooled_raw("bures", ps),
                      pooled_raw("euclid_matched", ps)))
    for other, lab in (("naive", "naive averaging"), ("parent_B", "Parent B alone")):
        q = common("fac_bures_sinkhorn", other)
        fam.append(paired([ret(p, "fac_bures_sinkhorn") for p in q], [ret(p, other) for p in q],
                          f"full pipeline - {lab}"))
    q = common("fac_bures_sinkhorn")
    fam.append(paired([ret(p, "fac_bures_sinkhorn") for p in q], [100.0] * len(q),
                      "full pipeline - better parent"))
    families["Controls and baselines"] = fam

    fam = []
    for syn in ["bures", "euclidean", "identity_pad"]:
        for a in ["sinkhorn", "hungarian"]:
            q = common(f"fac_{syn}_{a}", f"fac_{syn}_none")
            fam.append(paired([ret(p, f"fac_{syn}_{a}") for p in q], [ret(p, f"fac_{syn}_none") for p in q],
                              f"{syn}: {a} - none"))
    families["Alignment mechanism"] = fam

    fam = []
    for m, lab in (("macro_proportional", "proportional"), ("macro_fgw_a0", "alpha=0"),
                   ("macro_fgw_a1", "alpha=1")):
        q = common("fac_bures_none", m)
        fam.append(paired([ret(p, "fac_bures_none") for p in q], [ret(p, m) for p in q],
                          f"FGW(alpha=0.4) - {lab}   [Bures, no alignment]"))
    q = common("fac_bures_sinkhorn", "macro_proportional")
    fam.append(paired([ret(p, "fac_bures_sinkhorn") for p in q], [ret(p, "macro_proportional") for p in q],
                      "full pipeline - reduced (proportional+Bures, no alignment)"))
    families["Macro scale"] = fam

    fam = []
    for a, b, lab in (("resal_bures_none", "fac_bures_none", "Bures/none: residual-aligned - not"),
                      ("resal_euclidean_hungarian", "fac_euclidean_hungarian",
                       "Euclidean/Hungarian: residual-aligned - not"),
                      ("resal_bures_none", "resal_euclidean_hungarian",
                       "residual-aligned: Bures/none - Euclidean/Hungarian"),
                      ("abl_bures_matonly", "fac_bures_none", "Bures/none: keep B's LN+biases - not")):
        q = common(a, b)
        fam.append(paired([ret(p, a) for p in q], [ret(p, b) for p in q], lab))
    families["Diagnostics"] = fam

    say("\nStep-size sweep (retention %; t = weight on Parent A in the micro step, paper t=0.5)")
    say(f"{'':<12}" + "".join(f"{f't={t}':>10}" for t in ("0.10", "0.25", "0.50")))
    for syn in ("bures", "euclidean"):
        cells = []
        for m in (f"tsweep_{syn}_t0.10", f"tsweep_{syn}_t0.25", f"fac_{syn}_none"):
            _, v = vec(m)
            cells.append(f"{np.mean(v):.2f}" if v else "--")
        say(f"{syn:<12}" + "".join(f"{c:>10}" for c in cells))
    rs = [table[(p, "resal_bures_none")] for p in pairs if (p, "resal_bures_none") in table]
    if rs:
        say("Residual-stream match: corr of matched coordinates "
            f"{np.mean([r['res_corr_mean'] for r in rs]):.3f} (identity order "
            f"{np.mean([r['res_corr_identity_mean'] for r in rs]):.3f}); permuted-A prediction "
            f"agreement {np.mean([r['resal_A_pred_agreement'] for r in rs]):.4f} (should be 1)")

    say("\nPaired comparisons on retention (pts of better-parent accuracy); unit = parent pair")
    all_rows = []
    for name, fam in families.items():
        holm(fam)
        say(f"\n  {name}  (Holm within family)")
        say(f"  {'comparison':<58}{'n':>3}{'diff':>8}{'95% CI':>18}{'dz':>7}{'test':>9}{'p':>10}{'p_holm':>10}")
        for r in fam:
            ci = f"[{r['lo']:.2f}, {r['hi']:.2f}]" if not np.isnan(r["lo"]) else "--"
            say(f"  {r['label']:<58}{r['n']:>3}{r['diff']:>8.2f}{ci:>18}{r['dz']:>7.2f}{r['test']:>9}"
                f"{r['p']:>10.2g}{r['p_holm']:>10.2g}")
            all_rows.append({"family": name, **r})

    say("\nBy width (retention %, mean over the 3 depth pairs)")
    say(f"{'H':>5}" + "".join(f"{m:>16}" for m in ["bures", "euclidean", "identity_pad", "euclid_matched", "naive"]))
    for H in sorted({table[(p, 'parent_B')]["H"] for p in pairs if (p, 'parent_B') in table}):
        hp = [p for p in pairs if p.startswith(f"H{H}_")]
        cells = []
        for syn in ["bures", "euclidean", "identity_pad", "euclid_matched"]:
            q = [p for p in hp if all((p, f"fac_{syn}_{a}") in table for a in ARMS)]
            cells.append(f"{np.mean(pooled(syn, q)):.2f}" if q else "--")
        q = [p for p in hp if (p, "naive") in table]
        cells.append(f"{np.mean([ret(p, 'naive') for p in q]):.2f}" if q else "--")
        say(f"{H:>5}" + "".join(f"{c:>16}" for c in cells))

    if save:
        stem = os.path.splitext(CFG["results_path"] if path is None else path)[0]
        with open(stem + "_report.txt", "w") as f:
            f.write("\n".join(lines) + "\n")
        import csv
        with open(stem + "_tests.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in all_rows for k in r}))
            w.writeheader(); w.writerows(all_rows)
        write_latex(stem + "_table.tex", vec, len(pairs))
        try:
            plot_factorial(stem + "_factorial.png", pairs, table, ret)
        except Exception as e:
            print("figure skipped:", e)
        print(f"\nsaved: {stem}_report.txt, _tests.csv, _table.tex, _factorial.png")
    return families


def write_latex(fname, vec, n_pairs):
    def cell(m):
        _, v = vec(m)
        return f"${np.mean(v):.1f}\\pm{np.std(v, ddof=1) if len(v) > 1 else 0:.1f}$" if v else "--"
    L = ["\\begin{table}[t]",
         "\\caption{Zero-shot retention (\\% of the better parent's masked-token accuracy) for "
         f"pretrained BERT parents (Turc et al., 2019), {n_pairs} disjoint parent pairs, mean$\\pm$sd.}}",
         "\\label{tab:bert}", "\\centering\\footnotesize", "\\begin{tabular}{lccc}", "\\toprule",
         " & Sinkhorn & Hungarian & None\\\\", "\\midrule"]
    for syn, lab in (("bures", "Bures"), ("euclidean", "Euclidean"), ("identity_pad", "Identity pad"),
                     ("euclid_matched", "Euclidean, matched step")):
        L.append(f"{lab} & " + " & ".join(cell(f"fac_{syn}_{a}") for a in ARMS) + "\\\\")
    L += ["\\midrule", f"Naive averaging & \\multicolumn{{3}}{{c}}{{{cell('naive')}}}\\\\",
          f"Parent B alone & \\multicolumn{{3}}{{c}}{{{cell('parent_B')}}}\\\\",
          "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(fname, "w") as f:
        f.write("\n".join(L) + "\n")


def plot_factorial(fname, pairs, table, ret):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    syns = ["bures", "identity_pad", "euclid_matched", "euclidean"]
    colors = {"sinkhorn": "#2a6fdb", "hungarian": "#e08a1e", "none": "#6b6b6b"}
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    w = 0.26
    for gi, syn in enumerate(syns):
        for ai, a in enumerate(ARMS):
            m = f"fac_{syn}_{a}"
            v = [ret(p, m) for p in pairs if (p, m) in table]
            if not v:
                continue
            x = gi + (ai - 1) * w
            ax.bar(x, np.mean(v), w * 0.92, color=colors[a], label=a if gi == 0 else None)
            ax.scatter(np.full(len(v), x), v, s=6, color="black", zorder=3, linewidths=0)
    ax.set_xticks(range(len(syns)))
    ax.set_xticklabels(["Bures", "Identity pad", "Euclidean\n(matched step)", "Euclidean"])
    ax.set_ylabel("retention (% of better parent)")
    ax.legend(frameon=False, fontsize=8, title="alignment", title_fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)


_ = analyze()
