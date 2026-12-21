# Pre-registration: R1, revision experiment requested by review round 1

*Written 2026-11-29, before any R1 run (the R1p pilot used seeds 1000+ only). Frozen by the git tag
`prereg-r1`. Run list: `grokkit/experiments.py::R1_revision` (360 runs). Analysis: `python -m analysis.report r1`.
The review that motivated it is `review/03_review_round1.md` (critical points C2, C4 and C6).*

## 1. Why

The review raised three points that need new runs:

- **C2:** every "replication" reused seeds 0 to 19 (same splits, same initial weights). Same-seed re-runs differ
  by up to 600 steps (E1 vs the E9 base cell), more than the paper stated.
- **C4:** every result is in a 2-token, bidirectional, mean-pooled model at d_model 128.
- **C6:** the logit multiplier changes the attention temperature and also the logit-space learning rate of
  W_q and W_k. E9 could not separate the two.

## 2. Pilot (done before this document; seeds 1000 to 1004 only; `runs/R1p`, `logs/r1_pilot.log`)

A literature-style model, with 3 tokens [a, b, =], causal attention, readout at '=' and 30% data, grokked in all
20 pilot runs within 30k steps, under both beta2 0.999 (our recipe) and 0.98. We therefore keep our recipe
(beta2 0.999) for the R1-T arm. The pilot timings are not used in any test.

## 3. Design (seeds and budget 30,000 throughout; p = 97; H in {1, 8}; all else as the base recipe unless stated)

| Family | What | Seeds | Runs |
|---|---|---|---|
| A | base recipe, 25% data, **fresh seeds 20 to 39**, run twice (second copy labelled `rep`) | 20 | 80 |
| W | **d_model = 256** (d_head 256 and 32; d_ff 1024), 25% data | 0 to 19 | 40 |
| T | **3 tokens [a, b, =], causal, readout at '='**, 30% data | 0 to 19 | 40 |
| Q | emb_std 1.0, 25% data, 5 cells of (temperature multiplier, q/k learning-rate multiplier) | 0 to 19 | 200 |

Family Q cells (`R1_QK_CELLS`). The q/k learning-rate multiplier m sets the lr of the W_q, W_k projections
(and their biases) to lr·m and their weight decay to wd/m, so AdamW's decoupled decay per step, lr·wd, is
unchanged.

| Cell | Temperature mult | q/k lr mult | Meaning |
|---|---|---|---|
| base | 1 | 1 | base recipe (same session) |
| T- | 0.354 | 2.83 | softer logits; logit-space step size matched to base |
| T+ | 2.83 | 0.354 | sharper logits; step size matched |
| L- | 1 | 0.354 | base temperature; slower q/k learning |
| L+ | 1 | 2.83 | base temperature; faster q/k learning |

In E9, a multiplier m changed both the temperature and the logit-space step, by m. Here T± changes only the
temperature, and L± changes only the q/k step, each by the same factors (0.354, 2.83) as E9's family B.

## 4. Analysis (frozen; `cmd_r1`)

The per-seed statistic is d = log(t8 / t1), paired by seed. Censored runs enter at the budget.

### 4.1 Confirmatory: 5 tests, Holm-corrected together, alpha 0.05

Each is a two-sided sign-flip permutation test over seeds (10,000 flips), with a 95% bootstrap CI over seeds.

| Test | Quantity | Prediction |
|---|---|---|
| R1-A | mean d, family A first run (fresh seeds) | > 0 |
| R1-W | mean d, family W | > 0 |
| R1-T | mean d, family T | > 0 |
| R1-QT | mean of d(T+) − d(T−) | none (two-sided) |
| R1-QL | mean of d(L+) − d(L−) | none (two-sided) |

"Absent" requires the exp(95% CI) to lie inside [0.91, 1.10]. A non-significant result outside the margin is
inconclusive.

### 4.2 Secondary

- The same-seed noise floor: |t(rep) − t(first)| over the 40 family-A configurations (median, p90, max,
  fraction identical, Pearson r), and the H8/H1 ratio in the repeat.
- Per-cell H8 vs H1 table with `compare()` (3,000 permutations, Holm over the cells).

### 4.3 Requested re-analyses of existing data (post hoc; labelled as such in the paper)

These are not confirmatory: they were requested by the reviewer after the data were seen.

- E3: a Cox model with an interaction log2 H × log2 d_head, and seed-cluster bootstrap CIs (resampling seeds)
  for all E3 Cox coefficients; per-d_head slopes.
- E1: a seed-cluster bootstrap CI for the hazard ratio per doubling of H.
- The noise floor from existing data: E1 (25%, H in {1, 8}) vs the E9 base cell (same seeds, identical code path).
- Exploratory dynamics: per-head attention-gate std over training (recorded every 200 steps) for E9 cells.

## 5. Claims table (written before data)

| Result | Claim allowed | Not allowed |
|---|---|---|
| R1-A significant > 0 | "The slowdown replicates on 20 fresh seeds (new splits and initial weights)" | |
| R1-A not significant | The main claim is weakened: the abstract must say the fresh-seed replication failed or was inconclusive | "replicates" |
| R1-W significant > 0 | "It holds at d_model 256" | "at any width" |
| R1-T significant > 0 | "It holds in a 3-token causal model with readout at '='" | "in the standard setup of Nanda et al." (we keep our post-LN recipe) |
| R1-W or R1-T not significant | Restrict the abstract to the settings where it holds | |
| R1-QT significant, R1-QL not | "At a matched logit-space step size, temperature moderates the slowdown; the q/k learning rate does not detectably" (equivalence for QL only if its CI is inside the margin) | "temperature is the mechanism" |
| R1-QL significant, R1-QT not | "The E9 logit-scale effect is carried by the attention learning rate, not the temperature" | the temperature story |
| Both significant | "Both temperature and the q/k learning rate moderate it" | single-factor accounts |
| Neither significant | "The decomposition was inconclusive" | |
| Any sign opposite to a prediction | Report it as found | |

## 6. Procedure

Commit and tag `prereg-r1` from a clean tree. Then `python -m grokkit.run go R1 --workers 4`, then
`python -m analysis.report r1`, then `python -m analysis.export`. Commit and tag `data-r1`. Run all 360; no
interim looks; no added seeds.
