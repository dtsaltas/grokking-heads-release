"""Single-run training loop. `train_run(cfg)` returns a JSON-serialisable dict.

Measurement protocol (identical for every experiment):
  * full-batch AdamW; evaluation every `eval_every` steps on the full train
    set and the full held-out set, in eval mode (dropout off);
  * t_mem   : first eval with train accuracy >= 0.99
  * t50..t99: first eval with held-out accuracy >= 0.5/0.9/0.95/0.99
  * grok    : held-out accuracy >= thr at `stable_evals` consecutive evals;
              grok_step is the first of them (a single-eval blip never counts)
  * a run that has not grokked by max_steps is right-censored at max_steps.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import mech
from .config import Config
from .data import make_data
from .model import GrokTransformer, n_params


@functools.lru_cache(maxsize=1)
def _git_state():
    """(short sha, dirty?) of the code that produced the run; (None, None) outside a git checkout."""
    try:
        root = Path(__file__).resolve().parents[1]
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, timeout=5).stdout.strip() != ""
        return (sha or None), (dirty if sha else None)
    except Exception:   # noqa: BLE001
        return None, None


def _round(x, nd=5):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    return x


@torch.no_grad()
def _eval(model, X, y):
    model.eval()
    logits = model(X)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


def train_run(cfg: Config, out_dir: str | Path | None = None, device: str | None = None,
              verbose: bool = False) -> dict:
    cfg = cfg.resolved()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False       # full fp32 for reproducibility
    torch.backends.cudnn.allow_tf32 = False
    t_start = time.time()
    run_id = cfg.run_id()

    data = make_data(cfg.p, cfg.frac, cfg.split_seed, device, task=cfg.task, seq=cfg.seq)
    torch.manual_seed(cfg.init_seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg.init_seed)
    model = GrokTransformer(cfg).to(device)
    if cfg.qk_lr_mult == 1.0:
        groups = model.parameters()
    else:   # q/k get lr*m and wd/m, so AdamW's decoupled decay lr*wd is unchanged
        qk = [p_ for n_, p_ in model.named_parameters() if n_.startswith(("attn.q.", "attn.k."))]
        rest = [p_ for n_, p_ in model.named_parameters() if not n_.startswith(("attn.q.", "attn.k."))]
        groups = [{"params": rest},
                  {"params": qk, "lr": cfg.lr * cfg.qk_lr_mult, "weight_decay": cfg.wd / cfg.qk_lr_mult}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.wd,
                            betas=(cfg.beta1, cfg.beta2), fused=(device == "cuda"))

    Xtr, ytr, Xte, yte, Xall = (data[k] for k in ("X_tr", "y_tr", "X_te", "y_te", "X_all"))
    hist = {"step": [], "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [],
            "norm": [], "head_norm": []}
    diag_hist = {"step": [], "diag": []}
    sharp_hist = {"step": [], "stats": []}
    if cfg.sharp_diag:   # which rows of X_all (index a*p + b) are training inputs
        train_mask = torch.zeros(cfg.p * cfg.p, dtype=torch.bool, device=device)
        train_mask[data["X_tr"][:, 0] * cfg.p + data["X_tr"][:, 1]] = True
    summary = {"t_mem99": None, "t_mem100": None, "t50": None, "t90": None, "t95": None,
               "t99": None, "grok_step": None, "grokked": False, "diverged": False,
               "pre_intervention_grok": False}
    event = {}
    consec, cand = 0, None
    ckpt_dir = None
    if out_dir is not None and (cfg.ckpt_steps or cfg.ckpt_events):
        ckpt_dir = Path(out_dir) / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_ckpt(tag):
        if ckpt_dir is not None:
            torch.save(model.state_dict(), ckpt_dir / f"{run_id}_{tag}.pt")

    iv = cfg.intervene
    iv_done = iv is None
    last_step = 0

    for step in range(cfg.max_steps + 1):
        last_step = step
        if step % cfg.eval_every == 0:
            trl, tra = _eval(model, Xtr, ytr)
            tel, tea = _eval(model, Xte, yte)
            if not (np.isfinite(trl) and np.isfinite(tel)):
                summary["diverged"] = True
                break
            hist["step"].append(step)
            hist["train_loss"].append(trl); hist["train_acc"].append(tra)
            hist["test_loss"].append(tel); hist["test_acc"].append(tea)
            hist["norm"].append(mech.component_norms(model))
            hist["head_norm"].append(mech.head_norms(model))
            if step % cfg.diag_every == 0:
                diag_hist["step"].append(step)
                diag_hist["diag"].append(mech.diagnostics(model, Xall, cfg.p, fourier=(cfg.task == "add")))
            if cfg.sharp_diag and (step <= cfg.sharp_dense_until or step % cfg.diag_every == 0):
                sharp_hist["step"].append(step)
                sharp_hist["stats"].append(mech.sharpness(model, Xall, train_mask))
            # first-crossing events
            if summary["t_mem99"] is None and tra >= 0.99:
                summary["t_mem99"] = step
                if "mem" in cfg.ckpt_events:
                    save_ckpt(f"mem{step}")
            if summary["t_mem100"] is None and tra >= 1.0:
                summary["t_mem100"] = step
            for name, thr in (("t50", 0.5), ("t90", 0.9), ("t95", 0.95), ("t99", 0.99)):
                if summary[name] is None and tea >= thr:
                    summary[name] = step
            if step in cfg.ckpt_steps:
                save_ckpt(f"step{step}")
            # stable grokking
            if tea >= cfg.thr:
                if consec == 0:
                    cand = step
                consec += 1
            else:
                consec, cand = 0, None
            if consec >= cfg.stable_evals and not summary["grokked"]:
                summary["grokked"] = True
                summary["grok_step"] = cand
                if "grok" in cfg.ckpt_events:
                    save_ckpt(f"grok{cand}")
                if iv is not None and cand < iv["step"]:
                    # generalisation had already started before the heads were removed
                    summary["pre_intervention_grok"] = True
                if cfg.stop_after_grok:
                    break
            if verbose and step % (cfg.eval_every * 20) == 0:
                print(f"[{run_id}] step {step} train {tra:.3f} test {tea:.3f}", flush=True)

        # intervention (applied before the update of this step)
        if not iv_done and step == iv["step"]:
            event["intervention"] = mech.apply_intervention(
                model, iv, Xte, yte, seed=(cfg.init_seed or 0) + 12345)
            event["intervention"]["step"] = step
            iv_done = True
        if step == cfg.max_steps:
            break

        model.train()
        loss = F.cross_entropy(model(Xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    summary["last_step"] = last_step
    summary["censored"] = not summary["grokked"]
    summary["time"] = summary["grok_step"] if summary["grokked"] else last_step
    summary["final_train_acc"] = hist["train_acc"][-1] if hist["train_acc"] else None
    summary["final_test_acc"] = hist["test_acc"][-1] if hist["test_acc"] else None
    summary["n_params"] = n_params(model)
    summary["wall_s"] = round(time.time() - t_start, 2)
    summary["git_sha"], summary["git_dirty"] = _git_state()
    summary["torch"] = torch.__version__
    summary["device"] = device

    result = {"run_id": run_id, "config": cfg.to_dict(), "summary": summary,
              "events": event, "history": _round(hist), "diag": _round(diag_hist)}
    if cfg.sharp_diag:
        result["sharp"] = _round(sharp_hist, 6)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / f".{run_id}.json.tmp"
        with open(tmp, "w") as f:
            json.dump(result, f)
        os.replace(tmp, out_dir / f"{run_id}.json")
    return result
