# More attention heads slow grokking: code and data

Code, per-run data, frozen analysis plans and session log for the paper
*More attention heads slow grokking when attention logits start large* (Dean Tsaltas, Global Center for Advanced Studies).
The manuscript is under review at PLOS ONE.

Every table and figure in the paper regenerates from the per-run CSVs in `data/` without retraining.

## Contents

```
grokkit/        model (one-layer post-LN transformer), data, training loop, diagnostics, experiment grids, job runner
analysis/       censoring-aware statistics (KM, RMST, permutation and sign-flip tests, Cox), reports, export
paper/          make_figures.py (paper-only figures) and the LaTeX source (paper/plosone: submitted version; paper/tmlr: earlier version)
tests/          unit tests (statistics checked on simulations with known truth; model and group checks)
scripts/        smoke test, initial-weight calibration for the scale experiment, batch scripts
data/           one row per run: configuration, grokking step, censoring flag, code commit (`git_sha`) and dirty-tree flag (`git_dirty`)
results/        tables and figures produced by the analysis scripts
logs/           analysis and run logs
PLAN.md, MVP.md         analysis plan for the first experiments (frozen as prereg-v1)
PREREG_E9.md            pre-registration of the scale experiment (frozen as prereg-e9)
PREREG_R1.md            pre-registration of the revision experiment (frozen as prereg-r1)
PREREG_E10.md           pre-registration of the sharpness experiment (frozen as prereg-e10)
RUNLOG.md               session log: decisions and every deviation, append-only
```

## Runs

| File | Paper | Runs |
|---|---|---|
| `data/E1_runs.csv` | head-count sweep, p = 97 (Results: one head groks faster than eight) | 240 |
| `data/E1b_runs.csv` | replication at p = 113 (Results: one head groks faster than eight) | 40 |
| `data/E3_runs.csv` | head count × head dimension (Results: head count and head dimension interact) | 250 |
| `data/E5_runs.csv` | uniform attention (Results: uniform attention) | 40 |
| `data/E2_runs.csv` | recipe variants (S1 Appendix) | 140 |
| `data/E9_runs.csv` | scale experiment (Results: what moderates the slowdown) | 320 |
| `data/R1_runs.csv` | revision experiment: fresh seeds, width, causal model, multiplier vs. q/k learning rate (Results) | 360 |
| `data/E10_runs.csv` | sharpness experiment, fresh seeds 40-59 (Results: what moderates the slowdown); per-run sharpness in `data/E10_sharpness.csv` | 320 |
| `data/E0_runs.csv`, `data/R1p_runs.csv`, `data/diagnosis_old_recipe_runs.csv` | pilot and diagnostic runs (S1 Appendix) | 100 |

1,710 confirmatory runs in total, all of which grokked.

## Frozen plans

Each plan was frozen in version control before its data were collected. The release is a snapshot without
history; the tags point to these commits of the development repository:

| Tag | Commit | Date |
|---|---|---|
| prereg-v1 | d7e0103e2069 | 2026-10-10 |
| prereg-e9 | 3f1f3b4a95d3 | 2026-11-29 |
| prereg-r1 | 07761dd6bbe7 | 2026-11-29 |
| prereg-e10 | 38cff6192b47 | 2026-12-08 |

The `git_sha` and `git_dirty` columns in `data/*.csv` record the code version of every run.

## Reproduce the analysis (no GPU needed)

```bash
pip install -r requirements.txt
python -m analysis.report e1  --runs nowhere     # head-count sweep (also e1b, e2, e3, e5, e9, r1, e10)
python -m analysis.revision   --runs nowhere     # post hoc analyses (interaction model, m*l^k ranks)
python paper/make_figures.py                     # paper figures into paper/tmlr/figs
python -m pytest tests                           # unit tests (test_model needs torch)
```

`--runs nowhere` makes the reports read `data/*.csv` instead of raw run files. The training-dynamics
panel uses the logged diagnostics summarised in `results/R1_posthoc_dynamics.csv`.

## Re-run the experiments (GPU)

```bash
python scripts/smoke.py                          # tests, a tiny run and a throughput probe
python -m grokkit.run mvp list                   # stages and how many runs are done
python -m grokkit.run mvp go 1 --workers 4       # stage 1 = head-count sweep (stages 0-7)
python -m grokkit.run go R1 --workers 4          # revision experiment
python -m grokkit.run go E10 --workers 4         # sharpness experiment
python -m analysis.export                        # writes data/*.csv from runs/
```

Runs are resumable. All runs in the paper used one laptop RTX 4090 (16 GB), PyTorch 2.x and Python 3.13.
GPU kernels are not bit-for-bit deterministic, so repeated runs differ by a few hundred steps
(the paper's run-to-run noise paragraph quantifies this).

## Licence

Code (`grokkit/`, `analysis/`, `tests/`, `scripts/`, `paper/make_figures.py`): MIT licence, see `LICENSE`.
Data, results, logs, figures and documents (everything else): Creative Commons Attribution 4.0 International
(CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.

## Citation

If you use this code or data, please cite the paper and this archive (see `CITATION.cff`).
