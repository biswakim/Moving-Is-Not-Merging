"""
msot_pairs.py -- MSOT fusion of pretrained teacher/student Transformers of
different depth (12 vs 6 layers), across four Hugging Face model families.

Each family has an adapter that maps a layer to the operator dict used by
msot_ops (the same operators as the paper's ViT experiments and the BERT run):
  Wq, Wk, Wv, bq, bk, bv, Wo, bo, ln1_w, ln1_b, W1, b1, W2, b2, ln2_w, ln2_b
and exposes the non-block parameters (embeddings, final LN, LM head) under
canonical names so naive averaging can match them across families.

  bert / roberta : attention.self.{query,key,value}, attention.output.dense, ...
  distilbert     : attention.{q,k,v,out}_lin, sa_layer_norm, ffn.lin{1,2}, output_layer_norm
  gpt2           : attn.c_attn (Conv1D, stores W^T, q|k|v packed), attn.c_proj,
                   ln_1, mlp.c_fc, mlp.c_proj, ln_2 (pre-LN; LN keys are only labels)
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

import msot_ops as ops


def _g(t):
    return t.detach().cpu().double().clone()


def _set(p, v):
    with torch.no_grad():
        p.copy_(v.to(device=p.device, dtype=p.dtype))


class BertLike:
    """BERT and RoBERTa share layer structure; only the module prefixes differ."""

    def __init__(self, family):
        self.family = family

    def base(self, m):
        return m.bert if self.family == "bert" else m.roberta

    def layers(self, m):
        return self.base(m).encoder.layer

    def _pm(self, L):
        a = L.attention
        return {"Wq": a.self.query.weight, "bq": a.self.query.bias, "Wk": a.self.key.weight, "bk": a.self.key.bias,
                "Wv": a.self.value.weight, "bv": a.self.value.bias, "Wo": a.output.dense.weight,
                "bo": a.output.dense.bias, "ln1_w": a.output.LayerNorm.weight, "ln1_b": a.output.LayerNorm.bias,
                "W1": L.intermediate.dense.weight, "b1": L.intermediate.dense.bias,
                "W2": L.output.dense.weight, "b2": L.output.dense.bias,
                "ln2_w": L.output.LayerNorm.weight, "ln2_b": L.output.LayerNorm.bias}

    def extract(self, L):
        return {k: _g(p) for k, p in self._pm(L).items()}

    def load(self, L, blk):
        for k, p in self._pm(L).items():
            _set(p, blk[k])

    def shared(self, m):
        e = self.base(m).embeddings
        out = {"word_emb": e.word_embeddings.weight, "pos_emb": e.position_embeddings.weight,
               "emb_ln_w": e.LayerNorm.weight, "emb_ln_b": e.LayerNorm.bias}
        if self.family == "bert":
            h = m.cls.predictions
            out.update(head_dense_w=h.transform.dense.weight, head_dense_b=h.transform.dense.bias,
                       head_ln_w=h.transform.LayerNorm.weight, head_ln_b=h.transform.LayerNorm.bias,
                       head_bias=h.bias)
        else:
            h = m.lm_head
            out.update(head_dense_w=h.dense.weight, head_dense_b=h.dense.bias, head_ln_w=h.layer_norm.weight,
                       head_ln_b=h.layer_norm.bias, head_bias=h.bias)
        return out


class DistilBert:
    family = "distilbert"

    def base(self, m):
        return m.distilbert

    def layers(self, m):
        return m.distilbert.transformer.layer

    def _pm(self, L):
        a = L.attention
        return {"Wq": a.q_lin.weight, "bq": a.q_lin.bias, "Wk": a.k_lin.weight, "bk": a.k_lin.bias,
                "Wv": a.v_lin.weight, "bv": a.v_lin.bias, "Wo": a.out_lin.weight, "bo": a.out_lin.bias,
                "ln1_w": L.sa_layer_norm.weight, "ln1_b": L.sa_layer_norm.bias,
                "W1": L.ffn.lin1.weight, "b1": L.ffn.lin1.bias, "W2": L.ffn.lin2.weight, "b2": L.ffn.lin2.bias,
                "ln2_w": L.output_layer_norm.weight, "ln2_b": L.output_layer_norm.bias}

    extract = BertLike.extract
    load = BertLike.load

    def shared(self, m):
        e = m.distilbert.embeddings
        return {"word_emb": e.word_embeddings.weight, "pos_emb": e.position_embeddings.weight,
                "emb_ln_w": e.LayerNorm.weight, "emb_ln_b": e.LayerNorm.bias,
                "head_dense_w": m.vocab_transform.weight, "head_dense_b": m.vocab_transform.bias,
                "head_ln_w": m.vocab_layer_norm.weight, "head_ln_b": m.vocab_layer_norm.bias,
                "head_bias": m.vocab_projector.bias}


class GPT2:
    """Conv1D stores W^T (in, out); an nn.Linear port would store (out, in).
    Both are handled by checking the module type."""
    family = "gpt2"

    def base(self, m):
        return m.transformer

    def layers(self, m):
        return m.transformer.h

    @staticmethod
    def _w(mod):     # weight as (out, in)
        return mod.weight.t() if type(mod).__name__ == "Conv1D" else mod.weight

    @staticmethod
    def _setw(mod, W):
        _set(mod.weight, W.t() if type(mod).__name__ == "Conv1D" else W)

    def extract(self, L):
        a, f = L.attn, L.mlp
        W = _g(self._w(a.c_attn))
        b = _g(a.c_attn.bias)
        d = W.shape[1]
        return {"Wq": W[:d].clone(), "Wk": W[d:2 * d].clone(), "Wv": W[2 * d:].clone(),
                "bq": b[:d].clone(), "bk": b[d:2 * d].clone(), "bv": b[2 * d:].clone(),
                "Wo": _g(self._w(a.c_proj)), "bo": _g(a.c_proj.bias),
                "ln1_w": _g(L.ln_1.weight), "ln1_b": _g(L.ln_1.bias),
                "W1": _g(self._w(f.c_fc)), "b1": _g(f.c_fc.bias),
                "W2": _g(self._w(f.c_proj)), "b2": _g(f.c_proj.bias),
                "ln2_w": _g(L.ln_2.weight), "ln2_b": _g(L.ln_2.bias)}

    def load(self, L, blk):
        a, f = L.attn, L.mlp
        self._setw(a.c_attn, torch.cat([blk["Wq"], blk["Wk"], blk["Wv"]]))
        _set(a.c_attn.bias, torch.cat([blk["bq"], blk["bk"], blk["bv"]]))
        self._setw(a.c_proj, blk["Wo"]); _set(a.c_proj.bias, blk["bo"])
        _set(L.ln_1.weight, blk["ln1_w"]); _set(L.ln_1.bias, blk["ln1_b"])
        self._setw(f.c_fc, blk["W1"]); _set(f.c_fc.bias, blk["b1"])
        self._setw(f.c_proj, blk["W2"]); _set(f.c_proj.bias, blk["b2"])
        _set(L.ln_2.weight, blk["ln2_w"]); _set(L.ln_2.bias, blk["ln2_b"])

    def shared(self, m):
        t = m.transformer
        return {"word_emb": t.wte.weight, "pos_emb": t.wpe.weight, "final_ln_w": t.ln_f.weight,
                "final_ln_b": t.ln_f.bias}


def adapter_for(model):
    mt = model.config.model_type
    if mt in ("bert", "roberta"):
        return BertLike(mt)
    if mt == "distilbert":
        return DistilBert()
    if mt == "gpt2":
        return GPT2()
    raise ValueError(f"unsupported model type {mt}")


def n_heads(model):
    c = model.config
    return getattr(c, "num_attention_heads", None) or getattr(c, "n_heads", None) or c.n_head


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def slots_prop_split(m, n):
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


def fuse_child(B, adB, blocks_A, blocks_B, slots, nhead, synthesis="bures", alignment="sinkhorn",
               eps_sink=0.02, micro_lam=0.5):
    """The paper's pipeline: child = copy of Parent B; each slot fused as
    T(B_j, S_j; t = 1 - micro_lam), S_j a Parent-A block or a synthesised one."""
    t0 = time.time()
    stats = {}
    child = copy.deepcopy(B)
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
                short = ops.fuse_block(blocks_A[i1], blocks_A[i2], lam, nhead, synthesis, alignment, eps_sink, stats)
        else:
            short = blocks_A[s["parents"][0]]
        fused = ops.fuse_block(blocks_B[j], short, micro_lam, nhead, micro_rule, alignment, eps_sink, stats)
        adB.load(adB.layers(child)[j], fused)
    info = {"n_split_slots": n_split, "fuse_seconds": round(time.time() - t0, 1)}
    if "matched_steps" in stats:
        st = np.array(stats["matched_steps"])
        info.update(matched_step_mean=float(st.mean()), matched_clipped=int((st > 1).sum()))
    return child, info


def naive_average(A, adA, B, adB):
    """Depth-match by duplication (slot j <- A block floor(j m/n)), average every
    block parameter 50/50, and average the shared non-block parameters
    (embeddings, LN, LM head) wherever both models have them with equal shape."""
    child = copy.deepcopy(B)
    LA, LC = adA.layers(A), adB.layers(child)
    m, n = len(LA), len(LC)
    for j in range(n):
        a, b = adA.extract(LA[(j * m) // n]), adB.extract(LC[j])
        adB.load(LC[j], {k: 0.5 * a[k] + 0.5 * b[k] for k in b})
    sa, sc = adA.shared(A), adB.shared(child)
    for k, p in sc.items():
        if k in sa and sa[k].shape == p.shape:
            _set(p, 0.5 * _g(p) + 0.5 * _g(sa[k]))
    return child


def relative_displacement(child, B, ad):
    num = den = 0.0
    for lc, lb in zip(ad.layers(child), ad.layers(B)):
        for pc, pb in zip(lc.parameters(), lb.parameters()):
            pc, pb = pc.detach().cpu().double(), pb.detach().cpu().double()
            num += float(((pc - pb) ** 2).sum())
            den += float((pb ** 2).sum())
    return (num / den) ** 0.5
