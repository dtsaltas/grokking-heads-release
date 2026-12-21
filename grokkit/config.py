"""Experiment configuration.

One `Config` fully specifies one training run. Everything that can change the
outcome of a run is a field here, and the run id is a hash of all fields, so
two runs with the same id are the same experiment.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass


R1_FIELD_DEFAULTS = {"seq": "ab", "readout": "mean", "qk_lr_mult": 1.0}
E10_FIELD_DEFAULTS = {"sharp_diag": False, "sharp_dense_until": 2500}
# Fields added after the first runs. At these values they are dropped from the run-id hash, so every
# earlier run keeps its id; load.py also fills them in for run files written before they existed.
LATE_FIELD_DEFAULTS = {**R1_FIELD_DEFAULTS, **E10_FIELD_DEFAULTS}


@dataclass(frozen=True)
class Config:
    # ---- bookkeeping -----------------------------------------------------
    exp: str = "adhoc"            # experiment id, e.g. "E1"
    arm: str = ""                 # human-readable arm label within the experiment
    seed: int = 0                 # default for split_seed and init_seed
    split_seed: int | None = None  # train/test split (None -> seed)
    init_seed: int | None = None   # weight init + dropout RNG (None -> seed)

    # ---- task ------------------------------------------------------------
    task: str = "add"             # "add": (a+b) mod p   |   "s5": composition in S5 (p must be 120)
    p: int = 97                   # modulus (add) / number of group elements (s5)
    frac: float = 0.25            # fraction of the p*p pairs used for training

    # ---- architecture (single layer, two-token input [a, b]) ------------
    d_model: int = 128
    ff_mult: int = 4              # d_ff = ff_mult * d_model  (512 at d_model=128)
    n_heads: int = 8
    d_head: int | None = None     # None -> d_model // n_heads (original design)
    act: str = "relu"             # "relu" | "gelu"
    causal: bool = False          # False = bidirectional (as in the old scripts); True = decoder-only, position 0 cannot see position 1
    norm: str = "post"            # "post" (original) | "pre"
    attn_scale: str = "sqrt_dhead"  # "sqrt_dhead" | "fixed_dmodel" | "inv_dhead"
    attn_scale_mult: float = 1.0
    emb_init_std: float = 1.0     # std of token / position embedding init
    init: str = "default"         # "default" (torch nn.Linear) | "dmodel"
    dropout: float = 0.0          # residual dropout on attention/FF sublayer outputs
    uniform_attn: bool = False    # attention weights fixed to uniform averaging (control)
    attn_dropout: float = 0.0     # dropout on attention weights
    attn_drop_shared: bool = False  # one attention-dropout mask shared by all heads

    # ---- added for revision 1 (PREREG_R1.md); excluded from run_id at their defaults ----
    seq: str = "ab"               # "ab": two tokens [a, b] | "ab=": three tokens [a, b, =] ('=' is token id p)
    readout: str = "mean"         # "mean": mean-pool over positions | "last": read out at the last position
    qk_lr_mult: float = 1.0       # q/k projections train with lr*m and weight decay wd/m (lr*wd unchanged)

    # ---- optimisation ----------------------------------------------------
    lr: float = 1e-3
    wd: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.999            # AdamW default, as in the old scripts (0.98 did not grok in the smoke runs)
    max_steps: int = 15000        # budget; runs that have not grokked are right-censored here

    # ---- measurement -----------------------------------------------------
    eval_every: int = 50          # resolution of every step-time measurement
    diag_every: int = 200         # Fourier / attention-gate diagnostics
    # ---- added for E10 (PREREG_E10.md); excluded from run_id at their defaults ----
    sharp_diag: bool = False      # log attention sharpness (mech.sharpness) and per-head q/k/v norms
    sharp_dense_until: int = 2500  # ...at every eval up to this step, then every diag_every steps
    thr: float = 0.99             # grokking threshold on held-out accuracy
    stable_evals: int = 3         # threshold must hold for this many consecutive evals
    stop_after_grok: bool = True

    # ---- checkpoints / interventions --------------------------------------
    ckpt_steps: tuple = ()        # save state_dict at these steps
    ckpt_events: tuple = ()       # subset of ("mem", "grok"): save when the event fires
    intervene: dict | None = None  # see grokkit.mech.apply_intervention

    # ------------------------------------------------------------------
    def resolved(self) -> "Config":
        """Fill in derived defaults."""
        c = self
        if c.split_seed is None:
            c = dataclasses.replace(c, split_seed=c.seed)
        if c.init_seed is None:
            c = dataclasses.replace(c, init_seed=c.seed)
        if c.task == "s5" and c.p != 120:
            raise ValueError("task='s5' requires p=120 (number of elements of S5)")
        if c.task not in ("add", "s5"):
            raise ValueError(c.task)
        if c.seq not in ("ab", "ab=") or c.readout not in ("mean", "last"):
            raise ValueError((c.seq, c.readout))
        if c.sharp_diag and (c.seq != "ab" or c.causal or c.uniform_attn):
            raise ValueError("sharp_diag is defined for the two-token bidirectional model with learned attention")
        if c.d_head is None:
            if c.d_model % c.n_heads:
                raise ValueError("d_model must be divisible by n_heads when d_head is None")
            c = dataclasses.replace(c, d_head=c.d_model // c.n_heads)
        return c

    @property
    def d_ff(self) -> int:
        return self.ff_mult * self.d_model

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["ckpt_steps"] = list(d["ckpt_steps"])
        d["ckpt_events"] = list(d["ckpt_events"])
        return d

    @staticmethod
    def from_dict(d: dict) -> "Config":
        d = dict(d)
        d["ckpt_steps"] = tuple(d.get("ckpt_steps", ()))
        d["ckpt_events"] = tuple(d.get("ckpt_events", ()))
        fields = {f.name for f in dataclasses.fields(Config)}
        return Config(**{k: v for k, v in d.items() if k in fields})

    def run_id(self) -> str:
        c = self.resolved()
        d = c.to_dict()
        for k, v in LATE_FIELD_DEFAULTS.items():   # keep every earlier run id unchanged
            if d.get(k) == v:
                d.pop(k)
        blob = json.dumps(d, sort_keys=True, default=str)
        h = hashlib.sha1(blob.encode()).hexdigest()[:10]
        return f"{c.exp}-{h}"

    def replace(self, **kw) -> "Config":
        return dataclasses.replace(self, **kw)


def expected_param_count(c: Config) -> int:
    """Closed-form parameter count, used as a test against the built model."""
    c = c.resolved()
    d, H, dh, p, dff = c.d_model, c.n_heads, c.d_head, c.p, c.d_ff
    T = 3 if c.seq == "ab=" else 2
    emb = (p + (c.seq == "ab=")) * d + T * d  # token (+ '=') + learned absolute position
    qkv = 3 * (d * H * dh + H * dh)
    out = H * dh * d + d
    ln = 2 * (2 * d)                          # two LayerNorms (affine)
    if c.norm == "pre":
        ln += 2 * d                           # final LayerNorm
    ff = d * dff + dff + dff * d + d
    head = d * p + p
    return emb + qkv + out + ln + ff + head
