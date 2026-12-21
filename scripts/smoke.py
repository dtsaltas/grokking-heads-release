"""First thing to run on the GPU machine (works on Windows/macOS/Linux; no bash needed).

    python scripts/smoke.py

Runs the tests, a tiny end-to-end run and a throughput probe. Everything must pass before E0.
"""
import glob
import json
import statistics
import subprocess
import sys

PY = sys.executable


def run(title, *args):
    print(f"\n== {title} ==", flush=True)
    r = subprocess.run([PY, *args])
    if r.returncode != 0:
        print(f"\nFAILED: {title}. Fix this before running experiments (paste the output to Claude).")
        sys.exit(r.returncode)


def probe(d):
    w = [json.load(open(f))["summary"] for f in glob.glob(f"{d}/E0/*.json")]
    steps = sum(s["last_step"] for s in w)
    wall = sum(s["wall_s"] for s in w)
    print(f"{d}: {len(w)} runs, median wall {statistics.median(s['wall_s'] for s in w):.1f}s, "
          f"~{1000 * wall / max(1, steps):.2f} ms/step per process")


run("1. stats tests (no GPU)", "-m", "tests.test_survival")
run("2. group tests", "-m", "tests.test_groups")
run("3. model / training-loop tests", "-m", "tests.test_model")
run("4. GPU check", "-c", "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available());"
    "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU (it will run on CPU, slowly)')")
run("5. tiny end-to-end run (4 runs, 1 worker)", "-m", "grokkit.run", "go", "E0", "--limit", "4",
    "--workers", "1", "--verbose", "--out", "runs_smoke")
run("6. throughput probe (8 runs, 4 workers)", "-m", "grokkit.run", "go", "E0", "--limit", "8",
    "--workers", "4", "--out", "runs_smoke_par")
probe("runs_smoke"); probe("runs_smoke_par")
print("\nSMOKE OK. Next: python -m grokkit.run mvp go 0 --workers 4")
