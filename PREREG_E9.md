# Pre-registration: E9, scale moderators of the head-count slowdown

*Written 2026-11-29, before any E9 run. Frozen by the git tag `prereg-e9`. The run list is
`grokkit/experiments.py::E9_scale` (MVP stage 7). The analysis is `python -m analysis.report e9`. Both are
covered by the tag. Anything computed from E9 data that is not in that command is reported as exploratory.*

## 1. Why this experiment

Stage 5 (E2) found the H=8 / H=1 slowdown in 5 of 7 recipe variants. The two exceptions were inconclusive at
10 seeds, and both change a scale:

| E2 variant | Median ratio H8/H1 (95% CI) | What it changes |
|---|---|---|
| base | 1.30 (1.12 to 1.41) | (none) |
| emb_std = 0.02 | 1.07 (0.89 to 1.18) | embedding init std 1.0 -> 0.02 |
| scale = fixed_dmodel | 1.07 (0.96 to 1.20) | H=8 attention-logit scale 1/4 -> 1/sqrt(128); H=1 unchanged |

Std 0.02 is the GPT-style default. A reviewer can therefore read the main result as an artifact of a large
initialization. That is the most serious open threat to the paper. E9 tests whether the slowdown depends on
these scales in a dose-dependent way, and **which** scale carries the dependence.

## 2. Calibration (done before this document; uses no training data)

`scripts/calibrate_e9.py` builds the model **at initialization only** (seeds 1000 to 1019, pilot seeds) and
measures the RMS gap between the two attention logits over all p^2 inputs. The output is
`results/E9_init_calibration.csv`. Gap relative to base (mean over H=1 and H=8):

| emb_std | mult | Relative logit gap | Attention entropy (bits, 1 = uniform) |
|---|---|---|---|
| 1.0 | 1 | 1.000 | 0.88 |
| 0.3 | 1 | 0.092 | 0.999 |
| 0.1 | 1 | 0.012 | 1.000 |
| 0.02 | 1 | 0.0013 | 1.000 |
| 1.0 | 0.092 | 0.092 | 0.999 |
| 1.0 | 0.354 | 0.354 | 0.98 |
| 1.0 | 2.83 | 2.83 | 0.58 |
| 0.3 | 10.9 | 1.001 | 0.88 |

Two facts from this table shaped the design:

1. In this post-LN model attention reads the raw embeddings, so the initial logits scale roughly with
   emb_std^2. **At emb_std <= 0.3 attention is essentially uniform at initialization.** A smaller embedding
   is therefore also a softer attention temperature, and the two are confounded in E2.
2. The attention-logit multiplier (`attn_scale_mult`, applied to both head counts) can undo that. Setting
   mult = 10.9 restores the base logit scale with emb_std = 0.3. Setting mult = 0.092 gives emb_std = 1.0 the
   logit scale of emb_std = 0.3. Both constants come from this table (`E9_MULT_HI`, `E9_MULT_LO`).

## 3. Hypotheses

- **HA (embedding dose-response).** The log ratio log(t8/t1) decreases as emb_std decreases (mult = 1).
- **HB (logit-scale dose-response).** The log ratio decreases as the attention-logit multiplier decreases
  (emb_std = 1).
- **HC (which factor).** In the 2x2 {emb_std 1.0, 0.3} x {base logit scale, 0.092x logit scale}, the
  log ratio depends on the logit scale (C1), not on the embedding scale (C2).

**My expectation** (stated for the record; nothing depends on it): HB holds, HA holds, and in the 2x2, C1
is significant and C2 is not. This would mean that embedding scale matters only through the softness of
attention at initialization. Any of the other outcomes in section 6 is equally publishable.

## 4. Design

- One-layer model and base recipe exactly as stages 1 to 5 (p = 97, 25% data, d_model 128, post-LN,
  bidirectional attention, AdamW lr 1e-3, beta2 0.999, wd 1.0). The budget is **30,000 steps**, as in E2.
- H in {1, 8}, d_head = d_model / H (identical initial weights across H for a given seed, as before).
- Seeds 0 to 19 (confirmatory seeds; split and init shared across all cells for a given seed).
- 8 cells of (emb_init_std, attn_scale_mult):

| Cell | emb_std | mult | Family |
|---|---|---|---|
| base | 1.0 | 1 | A, B, C |
| | 0.3 | 1 | A, C |
| | 0.1 | 1 | A |
| | 0.02 | 1 | A |
| | 1.0 | 0.092 | B, C |
| | 1.0 | 0.354 (= 8^-1/2) | B |
| | 1.0 | 2.83 (= 8^1/2) | B |
| | 0.3 | 10.9 | C |

**Total: 8 x 2 x 20 = 320 runs.** The 0.354 level gives both head counts the logit scale that
`fixed_dmodel` gave H=8 alone in E2. The 2.83 level tests whether sharper attention increases the ratio.

## 5. Analysis (implemented in `analysis.report e9`; frozen)

**Outcome.** The grokking step, as in every stage: the first of 3 consecutive evaluations with held-out
accuracy >= 0.99, evaluated every 50 steps. A censored run enters at the budget (30,000). This is
conservative, since it shrinks the ratio when H=8 is censored. The number of censored runs is reported per cell.

**Per-seed statistic.** d(cell, seed) = log(t8 / t1), paired by seed.

### 5.1 Confirmatory (4 tests, Holm-corrected together, alpha = 0.05)

All four are two-sided sign-flip permutation tests over the 20 seeds (10,000 sign flips). Each reports a 95%
percentile bootstrap CI over seeds (5,000 resamples).

| Test | Per-seed quantity | Prediction |
|---|---|---|
| A | OLS slope of d on log10(emb_std) over the 4 family-A cells | > 0 |
| B | OLS slope of d on log10(mult) over the 4 family-B cells | > 0 |
| C1 | logit-scale effect: ((1.0, 1) + (0.3, 10.9) - (1.0, 0.092) - (0.3, 1)) / 2 | > 0 |
| C2 | embedding effect: ((1.0, 1) + (1.0, 0.092) - (0.3, 10.9) - (0.3, 1)) / 2 | about 0 |

**Equivalence.** An effect is called absent only if its 95% CI on the ratio scale, exp(CI), lies inside
**[0.91, 1.10]**, the same margin as the rest of the paper. Otherwise a non-significant result is called
inconclusive.

### 5.2 Secondary

- C3: the 2x2 interaction, (1.0, 1) - (1.0, 0.092) - (0.3, 10.9) + (0.3, 1). Sign-flip test, not Holm-corrected
  with the primaries.
- Per-cell H8 vs H1 contrasts with the existing `compare()` (stratified log-rank, paired block permutation,
  3,000 permutations, KM-median and RMST ratios with paired bootstrap CIs). Holm-corrected over the 8 cells.
  Equivalence check per cell on the RMST ratio CI.
- The base cell is a third replication of the main effect (30k budget, seeds 0 to 19).

### 5.3 Exploratory (labelled as such in the paper)

- Per-head-count grokking times across cells: does softer attention speed up both head counts, or only H=8?
- Any pattern in the figure (ratio against initial logit gap) beyond the four tests, for example a threshold or
  plateau below gap 0.1. The design expects a plateau because attention is already uniform at init there.
- Any use of training dynamics (attention entropy over training, Fourier diagnostics).

## 6. What each outcome allows (claims table, written before data)

| Result | Claim allowed | Claim NOT allowed |
|---|---|---|
| A significant, > 0 | "The slowdown shrinks as the embedding scale shrinks (factor X per 10x)" | "no slowdown at standard init" unless the 0.02 cell's CI is inside the margin |
| A not significant | "Embedding scale did not detectably moderate the effect at 20 seeds" | "the E2 exception was noise" unless the cell CI is in the margin |
| B significant, > 0 | "Softer attention logits shrink the slowdown; sharper ones enlarge it" | "temperature is the mechanism" |
| C1 significant, C2 not | "In the 2x2, the initial attention-logit scale, not the embedding scale, carries the moderation" (plus "the embedding effect is absent" only if C2's CI is inside the margin) | "embedding scale is irrelevant" without equivalence |
| C2 significant, C1 not | "Embedding scale moderates the effect through something other than the initial logit scale" | the temperature story |
| C1 and C2 both significant | "Both scales moderate the effect" | a single-factor account |
| Neither C1 nor C2 significant | "The 2x2 was inconclusive" | either single-factor account |
| Any sign opposite to the prediction | Report it as found; the abstract says so | |
| Effect present in all 8 cells | "The slowdown persists across a 1,000x range of initial logit scale" | "universal" |

Whatever the result, the paper's Section 7 changes from exploratory to confirmatory for these factors. The
abstract sentence on recipe dependence is rewritten from this table.

## 7. Known limitations of the design (stated now, not discovered later)

- `attn_scale_mult` scales the logits throughout training, not only at init. That also scales gradients into
  W_q and W_k, so "logit scale" means temperature plus an effective q/k learning-rate change.
- Changing emb_std also changes the relative size of the attention biases, the weight-decay dynamics of the
  embeddings, and the magnitude entering the first LayerNorm. The 2x2 holds the initial logit gap fixed but
  not these quantities.
- The compensation is matched on one statistic (RMS logit gap at init). At emb_std 0.3 with mult 10.9 the
  logits mix bias and signal terms in different proportions than at base.
- 20 seeds per cell. The minimum attainable permutation p is about 1e-4 for the sign-flip tests and 3e-4
  for the per-cell tests.

## 8. Procedure and deviations

1. Commit this document, the code and `results/E9_init_calibration.csv`. Tag `prereg-e9`. Run from a clean tree.
2. `python -m grokkit.run mvp go 7 --workers 4`, then `python -m analysis.report e9`, then
   `python -m analysis.export`. Commit `data/E9_runs.csv`, `results/E9_*` and the RUNLOG entry. Tag `data-stage7`.
3. **Stopping rule:** run all 320. No interim looks, and no added seeds based on results.
4. If runs diverge or crash, rerun them with the same config. Report diverged runs and exclude them, as
   `_clean()` already does.
5. Any change after the tag (code bug, budget, cell) is logged in `RUNLOG.md` with the reason, before the
   affected analysis is read where possible, and reported in the paper.
6. Compute estimate (E2's 140 runs at the same budget took about 45 minutes with 4 workers): about 2 to 3
   hours. The sharp-attention cell may be slower.
