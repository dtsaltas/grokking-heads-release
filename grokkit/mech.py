"""Mechanistic diagnostics and causal interventions.

Cheap diagnostics (norms) run at every eval; the heavier ones (Fourier
structure, attention-gate maps) run every `diag_every` steps. Everything here
is read-only w.r.t. training except `apply_intervention`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# norms
# --------------------------------------------------------------------------
@torch.no_grad()
def component_norms(model) -> dict:
    sq = lambda *ts: float(sum((t.float() ** 2).sum() for t in ts)) ** 0.5
    a = model.attn
    out = {
        "emb": sq(model.tok.weight, model.pos),
        "qkv": sq(a.q.weight, a.k.weight, a.v.weight),
        "o": sq(a.o.weight),
        "ff": sq(model.ff1.weight, model.ff2.weight),
        "unemb": sq(model.head.weight),
    }
    out["total"] = float(sum((p.float() ** 2).sum() for p in model.parameters())) ** 0.5
    return out


@torch.no_grad()
def head_norms(model) -> list:
    """Per-head weight norm sqrt(|Wq_h|^2+|Wk_h|^2+|Wv_h|^2+|Wo_h|^2)."""
    a = model.attn
    H, dh, d = a.H, a.dh, a.d
    n2 = torch.zeros(H, device=a.q.weight.device)
    for lin in (a.q, a.k, a.v):
        n2 += (lin.weight.view(H, dh, d) ** 2).sum((1, 2))
    n2 += (a.o.weight.view(d, H, dh) ** 2).sum((0, 2))
    return n2.sqrt().tolist()


# --------------------------------------------------------------------------
# Fourier structure
# --------------------------------------------------------------------------
@torch.no_grad()
def emb_fourier(model, k_top: int = 5) -> dict:
    """Fraction of token-embedding power in the k_top strongest frequencies.

    DFT over the token axis (length p); frequency k and p-k are merged; the DC
    component is excluded. High values = sparse Fourier embedding.
    """
    W = model.tok.weight.float()                       # p,d
    p = W.shape[0]
    F_ = torch.fft.fft(W, dim=0)
    pw = (F_.abs() ** 2).sum(1)                        # p
    half = p // 2
    pw_k = pw[1: half + 1] + torch.flip(pw[p - half:], dims=[0])   # freqs 1..half
    tot = pw_k.sum().clamp_min(1e-12)
    top = torch.topk(pw_k, min(k_top, half))
    return {
        "top_frac": float(top.values.sum() / tot),
        "top_freqs": (top.indices + 1).tolist(),
    }


@torch.no_grad()
def gate_stats(model, X_all, p: int, conc_k: int = 8) -> dict:
    """Per-head attention-gate maps over the whole (a,b) grid.

    With two tokens a head's attention is a scalar 'gate' per input: the weight
    the last position puts on the first token. Returns per head: std of the
    gate over inputs (0 = head ignores its input), mean gate, and the fraction
    of non-DC 2-D Fourier power in the top `conc_k` coefficients, plus the mean
    pairwise correlation of gate maps across heads (1 = all heads identical).
    """
    was_training = model.training
    model.eval()
    _, attn = model(X_all, return_attn=True)           # N,H,T,T
    if was_training:
        model.train()
    g = attn[:, :, -1, 0].float()                      # N,H  (query = last pos, key = token a)
    N, H = g.shape
    std = g.std(0)
    mean = g.mean(0)
    G = g.T.reshape(H, p, p)
    pw = torch.fft.fft2(G).abs() ** 2
    pw[:, 0, 0] = 0
    flat = pw.reshape(H, -1)
    conc = torch.topk(flat, conc_k, dim=1).values.sum(1) / flat.sum(1).clamp_min(1e-12)
    corr = float("nan")
    if H > 1:
        gz = g - g.mean(0, keepdim=True)
        gz = gz / gz.std(0, keepdim=True).clamp_min(1e-8)
        C = (gz.T @ gz) / N
        corr = float((C.sum() - C.diag().sum()) / (H * (H - 1)))
    return {
        "gate_std": std.tolist(),
        "gate_mean": mean.tolist(),
        "gate_conc": conc.tolist(),
        "gate_corr": corr,
    }


SHARP_STATS = ("abs_gap", "rms_gap", "gate_dev", "entropy", "gate_std", "committed")


@torch.no_grad()
def qkv_head_norms(model) -> dict:
    """Per-head Frobenius norms of W_q, W_k, W_v (rows of head h) and of their biases."""
    a = model.attn
    H, dh, d = a.H, a.dh, a.d
    out = {}
    for name, lin in (("q", a.q), ("k", a.k), ("v", a.v)):
        out[f"w{name}"] = lin.weight.float().view(H, dh, d).pow(2).sum((1, 2)).sqrt().tolist()
        out[f"b{name}"] = lin.bias.float().view(H, dh).pow(2).sum(1).sqrt().tolist()
    return out


@torch.no_grad()
def sharpness(model, X_all, train_mask) -> dict:
    """Attention sharpness on the actual inputs (PREREG_E10.md section 4.1). Two-token model only.

    For head h and query position q the scaled logit gap is Delta = z(key a) - z(key b), the difference of the
    pre-softmax scores as applied (including d_head^-1/2 and attn_scale_mult); the weight on key a is
    g = sigmoid(Delta). Per split ("train", "test") and statistic, the value is a [2][H] list (query, head):
      abs_gap   mean |Delta|              (the primary statistic, averaged over heads and q in the analysis)
      rms_gap   sqrt(mean Delta^2)
      gate_dev  mean |g - 1/2|
      entropy   mean attention entropy in bits (1 = uniform over the two keys)
      gate_std  std of g over inputs
      committed fraction of inputs with g < 0.1 or g > 0.9
    Plus per-head q/k/v weight and bias norms (qkv_head_norms).
    """
    was_training = model.training
    model.eval()
    a = model.attn
    a.keep_scores = True
    try:
        _, attn = model(X_all, return_attn=True)
        S = a.last_scores.float()                                  # N,H,T,T
    finally:
        a.keep_scores, a.last_scores = False, None
        if was_training:
            model.train()
    if S.shape[-1] != 2:
        raise ValueError("sharpness() is defined for two-token inputs")
    gap = S[..., 0] - S[..., 1]                                    # N,H,Tq
    g = attn[..., 0].float()                                       # N,H,Tq (weight on key a)
    p_ = attn.float().clamp_min(1e-12)
    ent = -(attn.float() * p_.log2()).sum(-1)                      # N,H,Tq
    out = {}
    for split, m in (("train", train_mask), ("test", ~train_mask)):
        G, P, E = gap[m], g[m], ent[m]
        vals = {
            "abs_gap": G.abs().mean(0), "rms_gap": G.pow(2).mean(0).sqrt(), "gate_dev": (P - 0.5).abs().mean(0),
            "entropy": E.mean(0), "gate_std": P.std(0), "committed": ((P < 0.1) | (P > 0.9)).float().mean(0),
        }
        out[split] = {k: v.T.tolist() for k, v in vals.items()}   # H,Tq -> [Tq][H]
    out.update(qkv_head_norms(model))
    return out


@torch.no_grad()
def diagnostics(model, X_all, p: int, fourier: bool = True) -> dict:
    """Fourier quantities are only meaningful for cyclic-group tasks (fourier=True)."""
    d = {"emb_fourier": emb_fourier(model) if fourier else {"top_frac": float("nan"), "top_freqs": []}}
    g = gate_stats(model, X_all, p)
    if not fourier:
        g["gate_conc"] = [float("nan")] * len(g["gate_conc"])
    d.update(g)
    return d


# --------------------------------------------------------------------------
# ablations / interventions
# --------------------------------------------------------------------------
@torch.no_grad()
def accuracy(model, X, y) -> float:
    was = model.training
    model.eval()
    acc = (model(X).argmax(-1) == y).float().mean().item()
    if was:
        model.train()
    return acc


@torch.no_grad()
def head_ablation_drops(model, X, y) -> list:
    """Accuracy drop when each *currently active* head is zeroed (inactive: 0)."""
    base = accuracy(model, X, y)
    mask = model.attn.head_mask
    drops = []
    for h in range(model.attn.H):
        if mask[h] == 0:
            drops.append(0.0)
            continue
        old = mask[h].item()
        mask[h] = 0.0
        drops.append(base - accuracy(model, X, y))
        mask[h] = old
    return drops


@torch.no_grad()
def uniform_attention_accuracy(model, X, y) -> float:
    """Test accuracy if attention is replaced by uniform averaging (no gating)."""
    old = model.attn.force_uniform_attn
    model.attn.force_uniform_attn = True
    try:
        return accuracy(model, X, y)
    finally:
        model.attn.force_uniform_attn = old


@torch.no_grad()
def apply_intervention(model, spec: dict, X_sel, y_sel, seed: int) -> dict:
    """Permanently remove heads (mask them to zero output).

    spec: {"step": int, "keep": int, "select": one of
           "random"    keep `keep` heads chosen uniformly,
           "norm_high" keep the `keep` heads with largest weight norm,
           "norm_low"  keep the `keep` heads with smallest weight norm,
           "abl_high"  keep the `keep` heads whose ablation hurts held-out accuracy most,
           "abl_low"   keep the `keep` heads whose ablation hurts it least}
    Selection by "abl_*" reads held-out labels for the *choice* only; nothing is
    trained on them. Removal is real removal (zero output, zero gradient), not
    freezing: removed heads no longer contribute or compete.
    """
    H = model.attn.H
    keep, select = spec["keep"], spec["select"]
    active = [h for h in range(H) if model.attn.head_mask[h] != 0]
    keep = min(keep, len(active))
    drops = head_ablation_drops(model, X_sel, y_sel)
    norms = head_norms(model)
    rng = np.random.default_rng(seed)
    if select == "random":
        kept = list(rng.choice(active, size=keep, replace=False))
    else:
        key = {"norm_high": lambda h: -norms[h], "norm_low": lambda h: norms[h],
               "abl_high": lambda h: -drops[h], "abl_low": lambda h: drops[h]}[select]
        kept = sorted(active, key=key)[:keep]
    kept = sorted(int(h) for h in kept)
    acc_before = accuracy(model, X_sel, y_sel)
    for h in active:
        if h not in kept:
            model.attn.head_mask[h] = 0.0
    return {
        "kept": kept,
        "removed": [h for h in active if h not in kept],
        "abl_drops_before": drops,
        "head_norms_before": norms,
        "acc_before": acc_before,
        "acc_after": accuracy(model, X_sel, y_sel),
    }
