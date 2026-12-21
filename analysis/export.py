"""Export per-run summaries to small, committable CSVs (data/<EXP>_runs.csv).

    python -m analysis.export [--runs runs] [--out data]

Raw run JSONs (full histories, ~100 KB each) stay out of git; these CSVs are what the paper's tables
and figures are computed from, so a reader can regenerate every number without rerunning training.
Also prints a provenance check: every run should come from one clean commit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .load import load_exp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    total = 0
    for d in sorted(p for p in Path(a.runs).iterdir() if p.is_dir() and any(p.glob("*.json"))):
        df = load_exp(a.runs, d.name)
        df = df.sort_values(["arm", "seed"]).reset_index(drop=True)
        df.to_csv(out / f"{d.name}_runs.csv", index=False)
        total += len(df)
        prov = df.groupby([df["git_sha"].fillna("none"), df["git_dirty"].fillna("n/a")]).size()
        parts = []
        for (sha, dirty), n in prov.items():
            parts.append(f"{sha}{'*' if str(dirty) == 'True' else ''}:{int(n)}")
        clean = len(prov) == 1 and str(prov.index[0][1]) == "False"
        flag = "" if clean else "   <-- check provenance"
        print(f"{d.name:5s} {len(df):5d} runs  grokked {int(df['event'].sum()):5d}  commits {' '.join(parts)}{flag}")
    print(f"wrote {total} rows to {out}/  (commit these; '*' = uncommitted changes when the run started)")


if __name__ == "__main__":
    main()
