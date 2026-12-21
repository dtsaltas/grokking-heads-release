#!/usr/bin/env bash
# Full pipeline, in priority order. Each step is resumable: re-running skips finished runs.
# STOP after E0 and read the gate (see PLAN.md 5). Set W to the worker count that saturated the GPU in smoke.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${W:-4}
python -m grokkit.run go E0 --workers $W && python -m analysis.report e0
read -p "E0 gate passed and PLAN.md frozen+tagged (git tag prereg-v1)? [y/N] " ok; [ "$ok" = "y" ] || exit 1
# S5 pilot: reads out whether S5 is learnable here and sets S5_BUDGET (edit grokkit/experiments.py, seeds 1000+ only)
python -m grokkit.run go E8p --workers $W && python -m analysis.report e8p
# Tier 1 -- the paper cannot exist without these
python -m grokkit.run go E1 --workers $W  && python -m analysis.report e1 && python -m analysis.report phases
python -m grokkit.run go E5 --workers $W  && python -m analysis.report e5
python -m grokkit.run go E3 --workers $W  && python -m analysis.report e3
python -m grokkit.run go E6 --workers $W  && python -m analysis.report e6
python -m analysis.mech_ckpt
# Tier 2 -- robustness and mechanism
python -m grokkit.run go E1b --workers $W && python -m analysis.report e1b
python -m grokkit.run go E4 --workers $W  && python -m analysis.report e4
python -m grokkit.run go E7 --workers $W  && python -m analysis.report e7
python -m grokkit.run go E2 --workers $W  && python -m analysis.report e2
python -m grokkit.run go E8 --workers $W  && python -m analysis.report e8
# Tier 3
python -m grokkit.run go E3b --workers $W && python -m analysis.report e3
python -m grokkit.run go E2b --workers $W && python -m analysis.report e2b
