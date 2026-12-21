# Pre-registration: E10, does attention on the actual inputs sharpen as m·ℓ² predicts, and does it track the slowdown?

*Written 2026-12-07 and finalised 2026-12-08 (P4 margin kept at ±0.2, b_ℓ/b_m reading rule added, all four
tests kept confirmatory), before any E10 run and before any look at the attention diagnostics already logged
in E9 or R1 (see section 2 for exactly what has been seen). To be frozen by the git tag `prereg-e10` together
with the run list `grokkit/experiments.py::E10_sharpness`, the new diagnostics, and `python -m analysis.report
e10`. Anything computed from E10 data that is not in that command is reported as exploratory.*

## 1. Why

The paper's post hoc account (Section 6, Figure 4c) is that the head-count slowdown is set by the
attention-logit scale the model reaches during training. Under AdamW, the logit multiplier m and the
query–key learning-rate multiplier ℓ set that scale, roughly as m·ℓ², once the weight norms equilibrate
(timescale 1/(ηλ) = 1,000 steps). On seeds 0–19 the geometric-mean H8/H1 ratio of the nine embedding-std-1.0
cells lines up with m·ℓ² (Spearman 0.99). But:

- the exponent 2 was chosen after seeing the data, and k from 1.5 to 3 fits about as well;
- nothing has measured the logit scale itself, so "trained logit scale" is inferred, not observed;
- an earlier exploratory measure (input dependence of the eight-head gates, steps 0–1,000) tracked the slowdown
  across cells (ρ 0.89) but not across seeds within a cell (−0.09), so a cell-level association may only
  restate the design.

E10 measures attention sharpness on the actual inputs during the post-memorisation period, on fresh seeds. It
asks four things: does the m·ℓ² ordering of the slowdown replicate (P1); do the settings sharpen attention
(P2); does ℓ weigh more than m in that sharpening, as the AdamW argument says (P3); and does sharpness track
the slowdown across seeds within a cell, where the design does not guarantee it (P4).

E10 is correlational. It can support or undercut the account, but it cannot show that sharpness causes the
slowdown. An intervention (section 9) is the causal follow-up.

## 2. What was seen before this document

- All grokking times of E9 and R1 (in the paper). From those, and only those, the window in section 4.2 was
  chosen: every E9/R1 run at embedding std 1.0 memorised (99% train accuracy) by step 200, and the earliest
  grokking step in the eight cells below is 2,300 (median 3,000–6,500).
- The paper's exploratory gate-std result quoted in section 1.
- The *structure* of the existing diagnostics: one R1 run file was opened on 2026-12-07 to list its keys
  (`gate_std`, `gate_mean`, `gate_conc`, `gate_corr`, logged every 200 steps). No values were analysed. The
  E9/R1 attention diagnostics stay unopened until E10's confirmatory analysis has been run.

## 3. Design

Seeds **40–59** (never used; R1 used 20–39, pilots 1000+). p = 97, 25% data, embedding std 1.0, budget 30,000,
H ∈ {1, 8}, all else the base recipe. Eight (m, ℓ) cells, the eight distinct cells of Figure 4c (the R1 base
cell and the E9 base cell coincide):

| Cell | m (logit mult.) | ℓ (q/k lr mult.) | m·ℓ² | log10 m | log10 ℓ | Source |
|---|---|---|---|---|---|---|
| B0.092 | 0.092 | 1 | 0.092 | −1.036 | 0 | E9 family B |
| L− | 1 | 0.354 | 0.125 | 0 | −0.451 | R1 |
| B0.354 | 0.354 | 1 | 0.354 | −0.451 | 0 | E9 family B |
| M+ | 2.83 | 0.354 | 0.354 | 0.451 | −0.451 | R1 (T+) |
| base | 1 | 1 | 1 | 0 | 0 | both |
| B2.83 | 2.83 | 1 | 2.83 | 0.451 | 0 | E9 family B |
| M− | 0.354 | 2.83 | 2.83 | −0.451 | 0.451 | R1 (T−) |
| L+ | 1 | 2.83 | 8 | 0 | 0.451 | R1 |

8 cells × 2 head counts × 20 seeds = **320 runs**. The same seed gives the same split and initial weights in
every cell and for both head counts, so seeds are paired across all 16 arms. ℓ is implemented as in R1 (lr·ℓ
and weight decay wd/ℓ for W_q, W_k and their biases).

Two matched pairs are built in: M+ and B0.354 share m·ℓ² = 0.354 with m differing eightfold, and M− and B2.83
share m·ℓ² = 2.83 likewise. log10 m and log10 ℓ are not collinear across the cells, so their separate weights
are identified (P3).

## 4. Measurements (new diagnostics; code frozen with the tag)

### 4.1 Per evaluation

Every 50 steps up to step 2,500, then every 200 steps to the end of the run, on all p² inputs, split into
training and held-out inputs:

- For each head h and query position q ∈ {1, 2}: the **scaled logit gap** Δ = z(key a) − z(key b), as applied
  inside the softmax (including d_head^−1/2 and m). With two keys the attention weight on key a is σ(Δ).
- Summaries per (h, q, split): mean |Δ|, RMS Δ, mean |g − ½|, mean attention entropy (bits), std of g over
  inputs, and the fraction of inputs with g < 0.1 or g > 0.9.
- Frobenius norms of W_q, W_k and W_v separately, per head (biases logged separately).

The existing diagnostics (`gate_*`, Fourier) are kept unchanged. New config fields get defaults that leave
the run IDs of all existing configs unchanged (as `R1_FIELD_DEFAULTS` did).

### 4.2 The primary sharpness statistic

For a run, **S = mean |Δ| over training inputs, heads and both query positions, averaged over the 31
evaluations at steps 500, 550, …, 2,000.** The window starts after memorisation (≤ 200 in all prior runs at
this setting) and ends before the earliest prior grokking (2,300). It is fixed in steps, not relative to each
run's grokking time, so that slower runs do not get a longer or later window. If any E10 run groks before step
2,000, its window is truncated at its last evaluation before grokking and the run is listed; this does not
change the window of other runs.

The analysis uses log S. S8 and S1 are S for the H=8 and H=1 runs of a seed in a cell, and D_S = log S8 −
log S1.

The slowdown statistic is d = log(t8/t1) per seed and cell, as in E9 and R1.

## 5. Analysis (frozen; `analysis.report e10`)

### 5.1 Confirmatory: four tests, Holm-corrected together, α = 0.05

Each per-seed statistic is computed across the eight cells for that seed. It is then tested by a two-sided sign-flip
permutation test over the 20 seeds (10,000 flips), with a 95% percentile bootstrap CI over seeds (10,000
resamples). Two-sided, as in E9 and R1; the predicted direction is used only by the claims table.

| Test | Per-seed statistic | Prediction |
|---|---|---|
| **P1** (replication of Fig. 4c) | OLS slope of d on log10(m·ℓ²) over the 8 cells | > 0 |
| **P2** (settings sharpen attention) | OLS slope of log S8 on log10(m·ℓ²) over the 8 cells | > 0 |
| **P3** (ℓ weighs more than m) | b_ℓ − b_m from the per-seed OLS fit log S8 = a + b_m log10 m + b_ℓ log10 ℓ | > 0 |
| **P4** (sharpness tracks the slowdown within cells) | see below | > 0 |

**P4** is a within-cell test. Within each cell, centre D_S and d across the 20 seeds. The statistic is the
Spearman correlation of the centred values pooled over the 8 cells (160 seed-cells). The null distribution
comes from permuting seed labels of D_S within each cell independently (10,000 permutations; two-sided p). The CI comes from
a bootstrap that resamples seeds (all 8 cells of a seed together). "No within-cell association" requires the
95% CI to lie inside **[−0.2, 0.2]**; otherwise a non-significant P4 is inconclusive. At n = 160 the CI
half-width is about 0.17, so even a true ρ = 0 gives a CI inside the margin less than half the time:
"inconclusive" is the expected outcome under no association, and it will be reported as such.

For P1 the paper's equivalence margin applies to the ratio: an absent m·ℓ² dependence would require exp(CI of
the slope) inside [0.91, 1.10] per decade.

### 5.2 Secondary (reported, not Holm-corrected with the primaries)

- P2 for H=1 (log S1) and for D_S.
- The ratio b_ℓ / b_m with a bootstrap CI over seeds, and whether it contains 2 (the AdamW argument's exponent).
  The AdamW equilibrium (timescale 1/(ηλ) = 1,000 steps) is only partly reached in steps 500–2,000, so the
  argument predicts a ratio between 1 and 2 in this window, approaching 2 later. A ratio of 1 or less
  contradicts the account; a ratio below 2 does not. The [1,000, 2,000] window (below) shows the trend.
- Matched pairs: log S8(M+) − log S8(B0.354) and log S8(M−) − log S8(B2.83), against the unmatched differences
  log S8(M+) − log S8(B2.83) and log S8(M−) − log S8(B0.354). Under m·ℓ² the matched differences are near
  zero and the unmatched ones are not. The same for d, with the paper's [0.91, 1.10] margin.
- P4 variants: log S8 against log t8 and log S1 against log t1 within cells; held-out inputs instead of
  training inputs; windows [200, 1,000] and [1,000, 2,000]; mean |g − ½| and entropy instead of mean |Δ|.
- Weight norms at step 2,000: slope of log(‖W_q‖·‖W_k‖) on log10 ℓ (the AdamW argument predicts about 2) and
  on log10 m (about 0).
- Per-cell H8 vs H1 contrasts with `compare()` as in E9 (KM median ratio, ratio of means/RMST ratio,
  geometric-mean ratio, t8 − t1), Holm over the 8 cells. These replicate the R1 and E9 cells on fresh seeds.

### 5.3 Exploratory (labelled as such)

- Sharpness trajectories over the whole run; when sharpening happens relative to memorisation and grokking.
- Sharp-but-constant vs input-dependent heads (mean |Δ| vs std of g); max over heads instead of mean.
- Whether S8 explains the cell-level ratios better than m·ℓ² (only 8 points; descriptive).
- Any comparison with the existing E9/R1 gate diagnostics (opened only after the confirmatory run).

## 6. Expectations (for the record; nothing depends on them)

P1 and P2 hold. P3 holds (b_ℓ > b_m), with b_ℓ / b_m between 1 and 2 (partial AdamW equilibrium; see 5.2). P4 is uncertain: the earlier
within-cell result for gate std was −0.09, and run-to-run noise in grokking time (median 250 steps) limits
what a within-cell correlation can detect. A null P4 is a likely outcome and would be reported as found.

## 7. Claims table (written before data)

| Result | Claim allowed | Not allowed |
|---|---|---|
| P1 significant > 0 | "On fresh seeds, the H8/H1 ratio increases with m·ℓ² (factor X per decade); the Figure 4c ordering replicates" | "m·ℓ² is the right combination" (exponent fixed, not tested here) |
| P1 not significant | Figure 4c is described as a post hoc pattern that did not replicate on fresh seeds; the paper says so | the trained-logit-scale account as supported |
| P2 significant > 0 | "The settings that enlarge the slowdown also sharpen eight-head attention on the training inputs in steps 500–2,000" | "sharpness causes the slowdown" |
| P3 significant > 0 | "In that sharpening the q/k learning rate weighs more than the logit multiplier, as the AdamW argument predicts" (and "consistent with exponent 2" only if the CI of b_ℓ/b_m contains 2) | "the exponent is 2" |
| P2 or P3 not significant | "Measured sharpness does not follow the predicted combination"; the account in the paper's discussion is weakened accordingly | the m·ℓ² account as a description of attention |
| P4 significant > 0 | "Across seeds within a cell, a larger eight-vs-one sharpness gap goes with a larger slowdown" | mediation or causation |
| P4 CI inside [−0.2, 0.2] | "Sharpness tracks the slowdown across settings but not across seeds within a setting"; cell-level association may only restate the design | "sharpness explains the slowdown" |
| P4 not significant, CI outside | "The within-cell test was inconclusive" | either of the two rows above |
| Any sign opposite to a prediction | Report it as found; the paper's discussion says so | |

## 8. Known limitations (stated now)

- Correlational throughout. P2 and P3 test whether the settings move sharpness as predicted; P4 tests a
  necessary but not sufficient condition for mediation.
- m multiplies Δ directly, so part of P2's m-dependence is mechanical. P3 is the informative test: at fixed
  weights S ∝ m, so b_m would be ln 10 ≈ 2.30 (natural log of S per decade of m). If S ∝ m·ℓ², b_ℓ would be
  twice that. The account predicts that ℓ, acting through weight growth, dominates. Because the equilibrium is
  only partly reached by step 2,000, a ratio b_ℓ / b_m below 2 does not contradict the account; a ratio of 1
  or less does.
- The window is fixed in steps from prior grokking times. If sharpening that matters happens later (after
  2,000 steps), the primary statistic misses it; the late windows are secondary only.
- One query–key summary (mean |Δ|) is primary. Other summaries are secondary, to limit forking paths.
- Two-token, post-LN, embedding std 1.0 only. The small-embedding cells, where the slowdown is absent, are not
  included (the logit gap there starts near zero); they could be added in a later experiment.
- P4's power is limited by run-to-run noise in t8 and t1. The design does not add seeds to fix this.

## 9. Not in this experiment (follow-ups)

- **Intervention:** fix the attention-logit scale after memorisation (QK normalisation with a fixed
  temperature, or a cap on |Δ|) at the base cell and at L+. The account predicts the slowdown shrinks. This
  is the causal test and would get its own pre-registration after E10.
- **Initial W_q, W_k scale at ℓ = 1:** the paper notes this untested prediction.

## 10. Procedure

1. Implement the diagnostics (section 4), `E10_sharpness` and `report e10`. Extend `make_synth` with a planted
   E10 effect (sharpness ∝ (m·ℓ²)^γ with a within-cell link to d) and check that P1–P4 recover it; pytest
   passes. Time 4 runs to confirm the diagnostic overhead (expected small; E9/R1 at these cells took about
   4.3 single-worker hours for 320 runs, so about 1.5 hours with 4 workers).
2. Commit this document and the code from a clean tree. Tag `prereg-e10`. Optional: external timestamp
   (Zenodo/OSF), as for the earlier tags.
3. `python -m grokkit.run go E10 --workers 4`, then `python -m analysis.report e10`, then
   `python -m analysis.export`. Commit `data/E10_runs.csv`, `results/E10_*` and a RUNLOG entry. Tag `data-e10`.
4. **Stopping rule:** run all 320. No interim looks at sharpness or grokking times, no added seeds.
5. Diverged or crashed runs are rerun with the same config, and reported. Any change after the tag is logged
   in `RUNLOG.md` with the reason, before the affected analysis is read where possible.
6. Only after step 3: open the E9/R1 gate diagnostics for the exploratory comparison in section 5.3.
