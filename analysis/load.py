"""Load run JSONs into a tidy DataFrame (one row per run)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from grokkit.config import LATE_FIELD_DEFAULTS

CFG_COLS = ["exp", "arm", "seed", "task", "uniform_attn", "p", "frac", "d_model", "ff_mult", "n_heads", "d_head", "act",
            "causal", "norm", "attn_scale", "attn_scale_mult", "qk_lr_mult", "seq", "readout", "emb_init_std", "init", "dropout", "attn_dropout",
            "attn_drop_shared", "lr", "wd", "beta2", "max_steps"]
SUM_COLS = ["t_mem99", "t_mem100", "t50", "t90", "t95", "t99", "grok_step", "grokked", "diverged",
            "pre_intervention_grok", "last_step", "censored", "time", "final_test_acc", "wall_s",
            "git_sha", "git_dirty"]


def load_exp(root, exp: str, csv_dir: str = "data") -> pd.DataFrame:
    """One row per run. Reads runs/<exp>/*.json; if there are none, falls back to the committed
    per-run summary data/<exp>_runs.csv (written by `python -m analysis.export`)."""
    files = sorted(Path(root, exp).glob("*.json")) if Path(root, exp).exists() else []
    if files:
        rows = []
        for f in files:
            r = json.loads(f.read_text())
            row = {"run_id": r["run_id"]}
            row.update({k: r["config"].get(k, LATE_FIELD_DEFAULTS.get(k)) for k in CFG_COLS})
            row.update({k: r["summary"].get(k) for k in SUM_COLS})
            iv = r["config"].get("intervene")
            row["iv_step"] = iv["step"] if iv else np.nan
            row["iv_keep"] = iv["keep"] if iv else np.nan
            row["iv_select"] = iv["select"] if iv else ""
            rows.append(row)
        df = pd.DataFrame(rows)
    else:
        f = Path(csv_dir, f"{exp}_runs.csv")
        if not f.exists():
            raise FileNotFoundError(f"no runs/{exp}/*.json and no {f}")
        df = pd.read_csv(f)
        df["iv_select"] = df["iv_select"].fillna("")
    if len(df):
        df["event"] = df["grokked"].astype(bool)
        df["total_attn_dim"] = df["n_heads"] * df["d_head"]
        df["attn_ratio"] = df["total_attn_dim"] / df["d_model"]
    return df


def load_json(root, exp: str, run_id: str) -> dict:
    return json.loads(Path(root, exp, f"{run_id}.json").read_text())


def threshold_time(df: pd.DataFrame, thr: str) -> tuple:
    """(time, event) for an alternative threshold column t50/t90/t95/t99 (censored at last_step)."""
    ev = df[thr].notna().to_numpy()
    t = np.where(ev, df[thr].fillna(0).to_numpy(), df["last_step"].to_numpy())
    return t.astype(float), ev
