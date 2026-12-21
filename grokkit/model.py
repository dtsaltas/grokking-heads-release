"""One-layer Transformer for two-token modular addition.

Faithful to the setup described in the drafts (post-LN, learned absolute
positions, mean-pooled readout, 223,457 parameters at d_model=128, d_ff=512),
with two additions needed for the new experiments:

* `d_head` can be set independently of `n_heads` (Q/K/V project to
  n_heads*d_head, the output projection maps n_heads*d_head back to d_model),
  so head count and head dimension are separable *without* touching d_ff.
* `head_mask` (buffer) and `force_uniform_attn` (flag) let us ablate heads or
  replace attention by uniform averaging for causal interventions.

Key property used by the study: when n_heads * d_head == d_model, the module
shapes -- and therefore the RNG draws at construction -- are identical for every
n_heads. The same seed gives *exactly the same initial weights* for H=1 and
H=8; only the grouping into heads differs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.H, self.dh, self.d = c.n_heads, c.d_head, c.d_model
        inner = self.H * self.dh
        # creation order q, k, v, o matters for seed-identical init across H
        self.q = nn.Linear(self.d, inner)
        self.k = nn.Linear(self.d, inner)
        self.v = nn.Linear(self.d, inner)
        self.o = nn.Linear(inner, self.d)
        if c.init == "dmodel":  # init independent of n_heads * d_head
            for m in (self.q, self.k, self.v, self.o):
                nn.init.normal_(m.weight, std=self.d ** -0.5)
                nn.init.zeros_(m.bias)
        if c.attn_scale == "sqrt_dhead":
            s = self.dh ** -0.5
        elif c.attn_scale == "fixed_dmodel":
            s = self.d ** -0.5
        elif c.attn_scale == "inv_dhead":
            s = 1.0 / self.dh
        else:
            raise ValueError(c.attn_scale)
        self.scale = s * c.attn_scale_mult
        self.causal = c.causal
        self.attn_dropout = c.attn_dropout
        self.shared = c.attn_drop_shared
        self.register_buffer("head_mask", torch.ones(self.H))
        self.force_uniform_attn = c.uniform_attn   # permanent uniform averaging (control arm)
        self.keep_scores = False    # diagnostics only (mech.sharpness): keep the scaled pre-softmax scores
        self.last_scores = None

    def forward(self, x, return_attn: bool = False):
        B, T, _ = x.shape
        H, dh = self.H, self.dh
        q = self.q(x).view(B, T, H, dh).transpose(1, 2)   # B,H,T,dh
        k = self.k(x).view(B, T, H, dh).transpose(1, 2)
        v = self.v(x).view(B, T, H, dh).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * self.scale   # B,H,T,T
        if self.keep_scores:
            self.last_scores = scores.detach()
        allowed = None
        if self.causal:
            allowed = torch.ones(T, T, device=x.device).tril().bool()
            scores = scores.masked_fill(~allowed, float("-inf"))
        if self.force_uniform_attn:
            base = allowed.float() if allowed is not None else torch.ones(T, T, device=x.device)
            attn = (base / base.sum(-1, keepdim=True)).expand(B, H, T, T)
        else:
            attn = scores.softmax(-1)
        if self.training and self.attn_dropout > 0:
            if self.shared:  # one mask per (example, query, key), shared by all heads
                m = F.dropout(torch.ones(B, 1, T, T, device=x.device, dtype=attn.dtype),
                              self.attn_dropout, True)
                attn = attn * m
            else:
                attn = F.dropout(attn, self.attn_dropout, True)
        out = attn @ v                                     # B,H,T,dh
        out = out * self.head_mask.view(1, H, 1, 1)
        out = out.transpose(1, 2).reshape(B, T, H * dh)
        out = self.o(out)
        return (out, attn) if return_attn else out


class GrokTransformer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        c = c.resolved()
        self.cfg = c
        d, p = c.d_model, c.p
        T = 3 if c.seq == "ab=" else 2
        self.tok = nn.Embedding(p + (c.seq == "ab="), d)
        nn.init.normal_(self.tok.weight, std=c.emb_init_std)
        self.pos = nn.Parameter(torch.randn(T, d) * c.emb_init_std)
        self.readout_last = c.readout == "last"
        self.attn = Attention(c)
        self.ln1 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, c.d_ff)
        self.ff2 = nn.Linear(c.d_ff, d)
        self.ln2 = nn.LayerNorm(d)
        self.ln_f = nn.LayerNorm(d) if c.norm == "pre" else None
        self.head = nn.Linear(d, p)
        self.act = {"relu": F.relu, "gelu": F.gelu}[c.act]
        self.drop = nn.Dropout(c.dropout)
        self.post = c.norm == "post"

    def forward(self, X, return_attn: bool = False):
        x = self.tok(X) + self.pos[None, : X.shape[1]]     # B,2,d
        attn_w = None
        if self.post:
            a = self.attn(x, return_attn=return_attn)
            if return_attn:
                a, attn_w = a
            x = self.ln1(x + self.drop(a))
            f = self.ff2(self.act(self.ff1(x)))
            x = self.ln2(x + self.drop(f))
        else:
            a = self.attn(self.ln1(x), return_attn=return_attn)
            if return_attn:
                a, attn_w = a
            x = x + self.drop(a)
            f = self.ff2(self.act(self.ff1(self.ln2(x))))
            x = self.ln_f(x + self.drop(f))
        logits = self.head(x[:, -1] if self.readout_last else x.mean(dim=1))   # last-position or mean-pooled readout
        return (logits, attn_w) if return_attn else logits


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
