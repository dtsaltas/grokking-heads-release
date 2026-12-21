#!/usr/bin/env bash
# First thing to run on the GPU machine. Everything here must pass before any real experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== 1. stats tests (no GPU) =="; python -m tests.test_survival
echo "== 2. model / training-loop tests =="; python -m tests.test_model
echo "== 3. GPU check =="; python - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
PY
echo "== 4. tiny end-to-end run (E0, 4 runs, verbose) =="
python -m grokkit.run go E0 --limit 4 --workers 1 --verbose --out runs_smoke
echo "== 5. throughput probe: 4 parallel workers =="
python -m grokkit.run go E0 --limit 8 --workers 4 --out runs_smoke_par
python - <<'PY'
import json, glob, statistics
for d in ("runs_smoke", "runs_smoke_par"):
    w = [json.load(open(f))["summary"] for f in glob.glob(f"{d}/E0/*.json")]
    steps = [s["last_step"] for s in w]; wall = [s["wall_s"] for s in w]
    print(d, "runs", len(w), "median wall", statistics.median(wall), "s;",
          "ms/step ~", round(1000 * sum(wall) / max(1, sum(steps)), 2))
PY
echo "smoke OK -- now: python -m grokkit.run go E0 --workers 4"
