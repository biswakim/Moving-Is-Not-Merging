# %% [markdown]
# ## 1. Configuration

# %%
import os, sys, json, gc, time, math, shutil, glob, importlib, zlib
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.getcwd())
import msot_ops as ops, msot_pairs as MP
ops = importlib.reload(ops); MP = importlib.reload(MP)

QUICK = os.environ.get("MSOT_QUICK", "0") == "1"      # one pair, small evaluation set: checks the setup
DRYRUN = os.environ.get("MSOT_DRYRUN", "0") == "1"    # offline: tiny random models, synthetic text

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("pairs_out")
PAIRS = [   # Parent B = 12-layer teacher, Parent A = its 6-layer distilled student
    dict(name="bert-uncased", teacher="google-bert/bert-base-uncased", student="distilbert/distilbert-base-uncased", task="mlm"),
    dict(name="bert-cased", teacher="google-bert/bert-base-cased", student="distilbert/distilbert-base-cased", task="mlm"),
    dict(name="mbert", teacher="google-bert/bert-base-multilingual-cased",
         student="distilbert/distilbert-base-multilingual-cased", task="mlm"),
    dict(name="roberta", teacher="FacebookAI/roberta-base", student="distilbert/distilroberta-base", task="mlm"),
    dict(name="gpt2", teacher="openai-community/gpt2", student="distilbert/distilgpt2", task="clm"),
]
CFG = dict(n_eval_seqs=1024, seq_len=128, n_calib=32, mask_prob=0.15, data_seed=0, eval_batch=16,
           alpha=0.4, beta=0.5, eps_fgw=0.02, eps_sink=0.02, min_parent_acc=0.10,
           results_path=os.path.join(OUT_DIR, "msot_pairs_results.jsonl"))
if QUICK:
    PAIRS = PAIRS[:1]
    CFG.update(n_eval_seqs=128, results_path=os.path.join(OUT_DIR, "msot_pairs_QUICK.jsonl"))
if DRYRUN:
    CFG.update(n_eval_seqs=32, seq_len=32, n_calib=4, min_parent_acc=0.0,
               results_path=os.path.join(OUT_DIR, "msot_pairs_DRYRUN.jsonl"))
os.makedirs(OUT_DIR, exist_ok=True)
if os.path.isdir("/kaggle/input"):     # resume from an attached earlier output
    for f in glob.glob("/kaggle/input/**/" + os.path.basename(CFG["results_path"]), recursive=True)[:1]:
        if not os.path.exists(CFG["results_path"]):
            shutil.copy(f, CFG["results_path"]); print("resuming from", f)

DEVICE = "cpu"
if torch.cuda.is_available():
    try:
        float((torch.randn(64, 64, device="cuda") @ torch.randn(64, 64, device="cuda")).sum())
        DEVICE = "cuda"
    except Exception as e:
        print("CUDA visible but unusable -> switch the accelerator to 'GPU T4 x2'.", e)
ops.SINKHORN_DEVICE = DEVICE
print(f"OUT_DIR={OUT_DIR} device={DEVICE} QUICK={QUICK} DRYRUN={DRYRUN} pairs={[p['name'] for p in PAIRS]}")

# %% [markdown]
# ## 2. Data, models and evaluation

# %%
def load_wikitext(split):
    from datasets import load_dataset
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    for name, conf in [("Salesforce/wikitext", "wikitext-103-raw-v1"), ("wikitext", "wikitext-103-raw-v1"),
                       ("Salesforce/wikitext", "wikitext-2-raw-v1")]:
        try:
            ds = load_dataset(name, conf, split=split)
            return [t for t in ds["text"] if t.strip() and not t.strip().startswith("=")], f"{name}:{conf}"
        except Exception as e:
            print("  could not load", name, conf, type(e).__name__)
    raise RuntimeError("Could not load WikiText (is Internet enabled?)")


class _StubTok:      # DRYRUN only
    cls_token_id, sep_token_id, mask_token_id, vocab_size = 1, 2, 3, 500
    def __call__(self, lines, add_special_tokens=False):
        return {"input_ids": [[5 + (hash(w) % 490) for w in l.split()] for l in lines]}


TEXT = None
if not DRYRUN:
    TEXT = {"test": load_wikitext("test")[0], "validation": load_wikitext("validation")[0]}


def make_seqs(tok, lines, n, L, seed, specials):
    body = L - 2 if specials else L
    ids = []
    for k in range(0, len(lines), 2000):
        for e in tok(lines[k:k + 2000], add_special_tokens=False)["input_ids"]:
            ids.extend(e)
    n_av = len(ids) // body
    pick = np.sort(np.random.default_rng(seed).choice(n_av, size=min(n, n_av), replace=False))
    if specials:
        return torch.tensor([[tok.cls_token_id] + ids[k * body:(k + 1) * body] + [tok.sep_token_id] for k in pick])
    return torch.tensor([ids[k * body:(k + 1) * body] for k in pick])


def build_data(tok, task):
    if DRYRUN:
        g = torch.Generator().manual_seed(0)
        mk = lambda n: torch.randint(5, 500, (n, CFG["seq_len"]), generator=g)
        ev, cal = mk(CFG["n_eval_seqs"]), mk(CFG["n_calib"])
        if task == "mlm":
            ev[:, 0], ev[:, -1], cal[:, 0], cal[:, -1] = 1, 2, 1, 2
    else:
        sp = task == "mlm"
        ev = make_seqs(tok, TEXT["test"], CFG["n_eval_seqs"], CFG["seq_len"], CFG["data_seed"], sp)
        cal = make_seqs(tok, TEXT["validation"], CFG["n_calib"], CFG["seq_len"], CFG["data_seed"] + 1, sp)
    d = {"seqs": ev, "calib": cal, "task": task}
    if task == "mlm":
        gm = torch.Generator().manual_seed(CFG["data_seed"])
        special = (ev == tok.cls_token_id) | (ev == tok.sep_token_id)
        mask = (torch.rand(ev.shape, generator=gm) < CFG["mask_prob"]) & ~special
        inp = ev.clone()
        inp[mask] = tok.mask_token_id
        d.update(inputs=inp, mask=mask)
    return d


def load_model(name, task, L_dry=None, family_dry=None):
    if DRYRUN:
        from transformers import (BertConfig, BertForMaskedLM, DistilBertConfig, DistilBertForMaskedLM,
                                  RobertaConfig, RobertaForMaskedLM, GPT2Config, GPT2LMHeadModel)
        torch.manual_seed(zlib.crc32(name.encode()))
        c = dict(bert=lambda: BertForMaskedLM(BertConfig(vocab_size=500, hidden_size=128, num_hidden_layers=L_dry,
                                                         num_attention_heads=2, intermediate_size=512)),
                 distilbert=lambda: DistilBertForMaskedLM(DistilBertConfig(vocab_size=500, dim=128, n_layers=L_dry,
                                                                           n_heads=2, hidden_dim=512)),
                 roberta=lambda: RobertaForMaskedLM(RobertaConfig(vocab_size=500, hidden_size=128,
                                                                  num_hidden_layers=L_dry, num_attention_heads=2,
                                                                  intermediate_size=512, pad_token_id=0)),
                 gpt2=lambda: GPT2LMHeadModel(GPT2Config(vocab_size=500, n_embd=128, n_layer=L_dry, n_head=2,
                                                         bos_token_id=0, eos_token_id=0)))[family_dry]
        return c().eval(), []
    from transformers import AutoModelForMaskedLM, AutoModelForCausalLM
    cls = AutoModelForMaskedLM if task == "mlm" else AutoModelForCausalLM
    model, info = cls.from_pretrained(name, output_loading_info=True)
    missing = [k for k in info.get("missing_keys", []) if not any(s in k for s in ("position_ids", "decoder.weight",
                                                                                   "vocab_projector.weight", "lm_head.weight"))]
    if missing:
        print(f"  WARNING {name}: weights missing from checkpoint: {missing[:6]}")
    return model.eval(), missing


@torch.no_grad()
def evaluate(model, d, bs=None):
    """MLM: accuracy at the masked positions. CLM: next-token accuracy over the window.
    Returns (metrics, predictions at the scored positions)."""
    bs = bs or CFG["eval_batch"]
    model.eval().to(DEVICE)
    correct = total = 0
    loss = 0.0
    preds = []
    for i in range(0, d["seqs"].shape[0], bs):
        if d["task"] == "mlm":
            x = d["inputs"][i:i + bs].to(DEVICE)
            m = d["mask"][i:i + bs].to(DEVICE)
            y = d["seqs"][i:i + bs].to(DEVICE)[m]
        else:
            x = d["seqs"][i:i + bs].to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            lg = model(input_ids=x, attention_mask=torch.ones_like(x)).logits
        if d["task"] == "mlm":
            lg = lg[m].float()
        else:
            lg = lg[:, :-1].reshape(-1, lg.shape[-1]).float()
            y = x[:, 1:].reshape(-1)
        loss += float(F.cross_entropy(lg, y, reduction="sum"))
        p = lg.argmax(-1)
        correct += int((p == y).sum())
        total += y.numel()
        preds.append(p.cpu())
    model.to("cpu")
    return {"acc": correct / total, "loss": loss / total}, torch.cat(preds)


@torch.no_grad()
def block_features(model, ad, d):
    model.eval().to(DEVICE)
    x = d["calib"].to(DEVICE)
    hs = ad.base(model)(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True).hidden_states[1:]
    model.to("cpu")
    return [h.reshape(-1, h.shape[-1]).double().cpu() for h in hs]

# %% [markdown]
# ## 3. Fusion runner (resumable)

# %%
ARMS = list(ops.ALIGNMENT_ARMS)


def specs():
    s = {"naive": dict(kind="naive")}
    for syn in ["bures", "euclidean", "identity_pad"]:
        for ali in ARMS:
            s[f"fac_{syn}_{ali}"] = dict(synthesis=syn, alignment=ali)
    for ali in ARMS:
        s[f"fac_euclid_matched_{ali}"] = dict(synthesis="euclid_matched", alignment=ali)
    for syn in ["bures", "euclidean", "euclid_matched"]:
        for t in (0.1, 0.25):
            s[f"tsweep_{syn}_t{t:.2f}"] = dict(synthesis=syn, alignment="none", micro_lam=1 - t)
    s["macro_proportional"] = dict(synthesis="bures", alignment="none", plan="proportional")
    s["macro_prop_split"] = dict(synthesis="bures", alignment="none", plan="prop_split")
    return s


def read_log():
    rows = []
    if os.path.exists(CFG["results_path"]):
        for line in open(CFG["results_path"]):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def log_row(row):
    with open(CFG["results_path"], "a+b") as f:
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row) + "\n").encode())


DRY_FAMILIES = {"bert-uncased": ("bert", "distilbert"), "bert-cased": ("bert", "distilbert"),
                "mbert": ("bert", "distilbert"), "roberta": ("roberta", "roberta"), "gpt2": ("gpt2", "gpt2")}


def run_pair(P):
    pid = P["name"]
    done = {r["method"] for r in read_log() if r.get("pair") == pid}
    S = specs()
    todo = [m for m in S if m not in done]
    if "SKIPPED" in done or (not todo and "tier0" in done):
        print(f"[{pid}] complete (cached)"); return
    t_pair = time.time()
    fam = DRY_FAMILIES[pid]
    B, missB = load_model(P["teacher"], P["task"], 4, fam[0])
    A, missA = load_model(P["student"], P["task"], 2, fam[1])
    adB, adA = MP.adapter_for(B), MP.adapter_for(A)
    if DRYRUN:
        tok = _StubTok()
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(P["teacher"])
        tokA = AutoTokenizer.from_pretrained(P["student"])
        va, vb = tokA.get_vocab(), tok.get_vocab()
        overlap = sum(1 for k, v in vb.items() if va.get(k) == v) / max(len(vb), 1)
        if overlap < 0.999:
            print(f"[{pid}] SKIPPED: teacher/student vocabularies differ (overlap {overlap:.3f})")
            return
        if overlap < 1:
            print(f"[{pid}] note: vocabularies agree on {overlap:.4f} of tokens")
    d = build_data(tok, P["task"])
    nhead = MP.n_heads(B)
    assert MP.n_heads(A) == nhead
    rA, predA = evaluate(A, d)
    rB, predB = evaluate(B, d)
    base = dict(pair=pid, task=P["task"], teacher=P["teacher"], student=P["student"],
                acc_A=rA["acc"], acc_B=rB["acc"], loss_A=rA["loss"], loss_B=rB["loss"],
                better=max(rA["acc"], rB["acc"], 1e-9), layers_A=len(adA.layers(A)), layers_B=len(adB.layers(B)),
                n_params_A=sum(p.numel() for p in A.parameters()), n_params_B=sum(p.numel() for p in B.parameters()))
    print(f"[{pid}] student A ({base['layers_A']}L, {base['n_params_A'] / 1e6:.0f}M) acc={rA['acc']:.4f} | "
          f"teacher B ({base['layers_B']}L, {base['n_params_B'] / 1e6:.0f}M) acc={rB['acc']:.4f}")
    for tag, r, miss in (("parent_A", rA, missA), ("parent_B", rB, missB)):
        if tag not in done:
            log_row({**base, "method": tag, **r, "missing_keys": miss})
    if min(rA["acc"], rB["acc"]) < CFG["min_parent_acc"]:
        print(f"[{pid}] SKIPPED: a parent is below {CFG['min_parent_acc']} (head not loaded?)")
        log_row({**base, "method": "SKIPPED"}); return
    blocks_A = [adA.extract(L) for L in adA.layers(A)]
    blocks_B = [adB.extract(L) for L in adB.layers(B)]
    if "tier0" not in done:
        log_row({**base, "method": "tier0", **ops.invariance_checks(blocks_B[0], blocks_A[0], nhead)})
    M, C1, C2 = ops.build_graph_costs(block_features(A, adA, d), block_features(B, adB, d), beta=CFG["beta"])
    T_fgw, solver = ops.fgw_plan(M, C1, C2, alpha=CFG["alpha"], epsilon=CFG["eps_fgw"])
    m, n = len(blocks_A), len(blocks_B)
    plans = {"fgw": ops.compute_interpolation_weights(T_fgw),
             "proportional": ops.compute_interpolation_weights(ops.proportional_plan(m, n)),
             "prop_split": MP.slots_prop_split(m, n)}
    for meth in todo:
        sp = S[meth]
        t0 = time.time()
        extra = {}
        if sp.get("kind") == "naive":
            child = MP.naive_average(A, adA, B, adB)
        else:
            slots = plans[sp.get("plan", "fgw")]
            child, info = MP.fuse_child(B, adB, blocks_A, blocks_B, slots, nhead, sp["synthesis"], sp["alignment"],
                                        CFG["eps_sink"], micro_lam=sp.get("micro_lam", 0.5))
            extra = dict(info, plan=sp.get("plan", "fgw"), synthesis=sp["synthesis"], alignment=sp["alignment"],
                         t=round(1 - sp.get("micro_lam", 0.5), 2),
                         slots=[list(s["parents"]) + ([round(s["lambda"], 3)] if s["split"] else []) for s in slots])
        r, pc = evaluate(child, d)
        row = {**base, "method": meth, **r, **extra,
               "agree_B": float((pc == predB).float().mean()), "agree_A": float((pc == predA).float().mean()),
               "rel_disp_from_B": MP.relative_displacement(child, B, adB), "seconds": round(time.time() - t0, 1)}
        log_row(row)
        print(f"[{pid}] {meth:<28} acc={r['acc']:.4f}  ret={100 * r['acc'] / base['better']:6.1f}%  "
              f"agreeB={row['agree_B']:.3f}  disp={row['rel_disp_from_B']:.3f}  ({row['seconds']}s)")
        del child
        gc.collect()
    del A, B
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print(f"[{pid}] done in {(time.time() - t_pair) / 60:.1f} min\n")

# %% [markdown]
# ## 4. Run

# %%
for P in PAIRS:
    try:
        run_pair(P)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"!! pair {P['name']} failed: {e} -- re-run this cell to retry")

# %% [markdown]
# ## 5. Analysis (unit = teacher/student pair, n = 5; Holm within family)

# %%
from scipy import stats as sps


def paired(a, b, label):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    r = dict(label=label, n=n, diff=d.mean() if n else np.nan, lo=np.nan, hi=np.nan, p=np.nan, test="--",
             wins=int((d > 0).sum()))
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


def analyze():
    rows = read_log()
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    T = {(r["pair"], r["method"]): r for r in rows}
    pairs = [P["name"] for P in PAIRS if (P["name"], "naive") in T and (P["name"], "SKIPPED") not in T]
    if not pairs:
        say("no results yet"); return
    ret = lambda p, m: 100 * T[(p, m)]["acc"] / T[(p, m)]["better"]
    S = specs()
    say("=" * 100)
    say("MSOT on pretrained teacher (12L) / distilled student (6L) pairs -- zero-shot, WikiText-103 test")
    say("=" * 100)
    say(f"{'pair':<14}{'task':>5}{'params A/B':>13}{'acc A':>8}{'acc B':>8}")
    for p in pairs:
        r = T[(p, "naive")]
        say(f"{p:<14}{r['task']:>5}{r['n_params_A'] / 1e6:>7.0f}/{r['n_params_B'] / 1e6:<5.0f}{100 * r['acc_A']:>8.2f}"
            f"{100 * r['acc_B']:>8.2f}")
    t0 = [T[(p, "tier0")] for p in pairs if (p, "tier0") in T]
    if t0:
        say("\nInvariance on real weights (max over pairs): row perm "
            f"{max(r['row_perm_rel_err'] for r in t0):.1e}, two-sided rotation "
            f"{max(r['feature_Q_two_sided_rel_err'] for r in t0):.1e}, hung-vs-none Bures matrices "
            f"{max(r['hung_vs_none_bures_matrices_maxdiff'] for r in t0):.1e}; one-sided rotation changes "
            f"{min(r['feature_Q_one_sided_rel_change'] for r in t0):.1%}-{max(r['feature_Q_one_sided_rel_change'] for r in t0):.1%}")
    say(f"\nRetention (% of the better parent) per pair; last columns mean, displacement, agreement with B")
    say(f"{'child':<30}" + "".join(f"{p[:10]:>11}" for p in pairs) + f"{'mean':>9}{'disp':>8}{'agreeB':>8}")
    for m in S:
        ok = [p for p in pairs if (p, m) in T]
        if len(ok) < len(pairs):
            continue
        say(f"{m:<30}" + "".join(f"{ret(p, m):>11.1f}" for p in pairs) + f"{np.mean([ret(p, m) for p in pairs]):>9.1f}"
            f"{np.mean([T[(p, m)]['rel_disp_from_B'] for p in pairs]):>8.3f}{np.mean([T[(p, m)]['agree_B'] for p in pairs]):>8.3f}")
    full = [p for p in pairs if all((p, m) in T for m in S)]
    if len(full) >= 3:
        v = lambda m: [ret(p, m) for p in full]
        pooled = lambda syn: [np.mean([ret(p, f"fac_{syn}_{a}") for a in ARMS]) for p in full]
        families = {
            "Interpolation rule and step length": [
                paired(pooled("bures"), pooled("euclidean"), "Bures - Euclidean, t=1/2 (pooled arms)"),
                paired(v("tsweep_bures_t0.10"), v("tsweep_euclidean_t0.10"), "Bures - Euclidean, same t=0.10"),
                paired(v("tsweep_bures_t0.25"), v("tsweep_euclidean_t0.25"), "Bures - Euclidean, same t=0.25"),
                paired(pooled("bures"), pooled("euclid_matched"), "Bures - matched Euclidean, t=1/2 (pooled)"),
                paired(v("tsweep_bures_t0.25"), v("tsweep_euclid_matched_t0.25"), "Bures - matched Euclidean, t=0.25"),
                paired(v("tsweep_bures_t0.10"), v("tsweep_euclid_matched_t0.10"), "Bures - matched Euclidean, t=0.10")],
            "Alignment": [paired(v(f"fac_{syn}_{a}"), v(f"fac_{syn}_none"), f"{syn}: {a} - none")
                          for syn in ("bures", "euclidean", "identity_pad") for a in ("sinkhorn", "hungarian")],
            "Baselines and depth plans": [
                paired(v("fac_bures_sinkhorn"), v("naive"), "full pipeline - naive averaging"),
                paired(v("fac_bures_sinkhorn"), [100 * T[(p, 'naive')]['acc_B'] / T[(p, 'naive')]['better'] for p in full],
                       "full pipeline - teacher (Parent B)"),
                paired(v("fac_bures_none"), v("macro_proportional"), "FGW - proportional (Bures, none)"),
                paired(v("macro_prop_split"), v("macro_proportional"), "proportional+split - proportional")]}
        say(f"\nPaired comparisons on retention points (n={len(full)} pairs)")
        all_rows = []
        for name, fam in families.items():
            holm(fam)
            say(f"\n  {name}  (Holm within family)")
            say(f"  {'comparison':<46}{'diff':>8}{'95% CI':>18}{'wins':>7}{'test':>9}{'p':>9}{'p_holm':>9}")
            for r in fam:
                ci = f"[{r['lo']:.2f}, {r['hi']:.2f}]" if not np.isnan(r["lo"]) else "--"
                say(f"  {r['label']:<46}{r['diff']:>8.2f}{ci:>18}{r['wins']:>4}/{r['n']:<2}{r['test']:>9}"
                    f"{r['p']:>9.2g}{r['p_holm']:>9.2g}")
                all_rows.append({"family": name, **r})
        rho = np.mean([T[(p, 'fac_bures_none')]['rel_disp_from_B'] / T[(p, 'fac_euclidean_none')]['rel_disp_from_B']
                       for p in full])
        say(f"\n  displacement ratio Bures/Euclidean at t=1/2: {rho:.2f}")
        import csv
        with open(os.path.join(OUT_DIR, "msot_pairs_tests.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in all_rows for k in r}))
            w.writeheader(); w.writerows(all_rows)
    stem = os.path.splitext(CFG["results_path"])[0]
    open(stem + "_report.txt", "w").write("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(pairs), figsize=(2.6 * len(pairs), 2.6), dpi=150, sharey=True, squeeze=False)
        for ax, p in zip(axes[0], pairs):
            for syn, col, lab, mk in (("euclidean", "#8c8c8c", "Euclidean", "o"), ("bures", "#2a6fdb", "Bures", "o"),
                                      ("euclid_matched", "#c46f1a", "Euclidean, matched", "s")):
                ms = [f"tsweep_{syn}_t0.10", f"tsweep_{syn}_t0.25", f"fac_{syn}_none"]
                if all((p, m) in T for m in ms):
                    ax.plot([T[(p, m)]["rel_disp_from_B"] for m in ms], [ret(p, m) for m in ms], marker=mk, color=col,
                            label=lab, lw=1.5, ms=4, ls="--" if syn == "euclid_matched" else "-")
            ax.set_title(p, fontsize=8); ax.set_xlabel("weight change from teacher", fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0][0].set_ylabel("zero-shot retention (%)"); axes[0][0].legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(stem + "_figure.png"); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("saved", stem + "_report.txt")


analyze()
