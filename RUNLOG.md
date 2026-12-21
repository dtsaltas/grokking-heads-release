# Run log

One entry per working session. Takes two minutes and saves you an hour after a break.
Get the sha from `git rev-parse --short HEAD`. Run only from a clean tree (`git status`).

```
## YYYY-MM-DD HH:MM
- goal:      (one line)
- commit:    <sha>   clean tree? y/n
- command:   python -m grokkit.run mvp go N --workers W
- result:    (what finished, what the report printed, gate verdict if any)
- surprises: (anything unexpected; copy to PARKING_LOT.md if it is an idea, NOT a todo)
- next:      (exactly one next command)
```

## Decisions (append only)

| Date | Decision | Reason |
|---|---|---|
| 2026-10-10 | MVP = 880 runs in 7 stages; `PLAN.md` full plan frozen as reference | Speed; first paper; gate B decides whether to continue |
| 2026-10-10 | Base recipe = bidirectional attention + beta2=0.999 (E0 smoke runs: causal + beta2=0.98 did not grok) | Matches the old scripts and Yildirim 2026; causal never grokked in the pilot |
| 2026-10-10 | Stage 5 (E2): replace variant `causal` by `emb_std=0.02` (same run count) | Pilot (n=5): gap vanished at emb_std=0.02 (1700 vs 1700); `causal` never groks so cannot test robustness. Hypothesis: effect depends on embedding scale. Supports claims-table row "E2". Dropped: `causal` (reported from E0). Decided before any confirmatory data |

## Deviations from the plan

*(Anything changed after `prereg-v1`: date, what, why, and whether outcome data had been seen.)*

## Sessions

## 2026-10-10 11:30
- goal:      install package on the laptop, run checks that need no GPU
- commit:    c341b50   clean tree? y
- command:   pytest tests/test_survival.py tests/test_groups.py (in a Linux VM; no torch, no GPU)
- result:    13 passed; all modules compile. NOT yet run: tests/test_model.py, scripts/smoke.py (need torch + the 4090)
- surprises: none
- next:      in a Windows terminal: cd C:\PhD\code\grokking-h1 ; python scripts/smoke.py

## 2026-10-10 11:40
- goal:      gate 0 (smoke) on the 4090 laptop
- commit:    051f669 (+ this change)   clean tree? y
- result:    16/16 tests pass; torch 2.14.1+cu126 on Python 3.13 (.venv); RTX 4090 Laptop (16 GB). ~2.5 ms/step single process, ~7.6 ms/step with 4 workers (4 workers give only ~1.3x total throughput)
- surprises: the 4 base H=1 runs (seeds 1000-1003, p=97, 25%, causal, beta2=0.98) did NOT grok in 15,000 steps (train 1.0, test ~0.000; below chance is expected for a memoriser on a Latin square). Gate A would fail as configured.
- finding:   the plan's base recipe (causal=True, beta2=0.98) was a guess where the drafts were silent. The old script grokking_exp8.py (C:\PhD\code\Grokking_exps) uses NON-causal attention and AdamW default betas (0.9, 0.999). Not yet known which difference matters.
- deviation: added E0 arm "old_recipe" (causal=False, beta2=0.999), 10 runs, BEFORE any gate-A data. E0 is now 80 runs; MVP total 890.
- next:      scripts\diagnose_old_recipe.bat

## 2026-10-10 11:55
- goal:      diagnose why the smoke runs did not grok
- commit:    490460f   clean tree? y
- command:   scripts\diagnose_old_recipe.bat  (E0 arm old_recipe: causal=False, beta2=0.999; 5 seeds x H in {1,8})
- result:    10/10 grokked. H=1 median 3250 (3150-3450), H=8 median 4350 (4100-4600), ratio 1.34. Pilot only (n=5): calibration, NOT evidence.
- surprises: analysis.report e0 raised KeyError because the H*|base arms were not in the subset that was run. Fixed (prints "gate not evaluated").
- decision:  base recipe := bidirectional attention + beta2=0.999 (the old scripts). Config defaults changed; E0/E2 variants flipped to causal=True and beta2=0.98. E0 back to 70 runs; MVP total 880. MVP stage 3 (E5) now runs the non-causal uniform arm (Yildirim's setting). The 10 diagnostic runs are in runs/diagnosis_old_recipe (kept, not part of E0).
- caveat:    the choice was made after seeing 4 H=1 failures with the old default and 10 successes with the new one; the direction H1<H8 was NOT used to choose it (H=8 was not run under the old default).
- next:      python scripts\smoke.py (tests again after the default change), then stage 0

## 2026-10-10 12:10
- goal:      re-run gate 0 after the default change
- result:    15/16; test_head_mask_and_uniform_attention failed because it assumed the old causal default (test bug). Fixed: explicit causal=True plus a non-causal case.
- next:      scripts\setup_windows.bat again, then stage 0

## 2026-10-10 12:20
- goal:      gate 0 after the recipe change
- commit:    f5bc95e   clean tree? y
- command:   scripts\setup_windows.bat
- result:    GATE 0 PASSED. 11/11 stats tests, 16/16 model tests, CUDA True (RTX 4090 Laptop). Base H=1 runs grok at ~2.7k-3.9k steps (12 smoke runs, seeds 1000-1007). ~2.5 ms/step single process; ~7.5 ms/step per process with 4 workers (about 1.3x total throughput vs 1 worker).
- note:      the same seed gave grok steps differing by 50-100 steps between the serial and parallel smoke runs (e.g. seed 1000: 3400 vs 3300). GPU kernels are not bitwise deterministic across processes. Resumed/rerun runs will not reproduce bit-for-bit. Say so in the paper (reproducible to within a few eval intervals; all analyses use the stored runs).
- next:      python -m grokkit.run mvp go 0 --workers 4 ; python -m analysis.report e0

## 2026-10-10 13:45
- goal:      stage 0 (E0 pilot), gate A
- commit:    09ba810   clean tree? y (all 70 runs)
- command:   python -m grokkit.run mvp go 0 --workers 4 ; python -m analysis.report e0
- result:    GATE A PASSED. Base: H1 median 3250 (10/10 grok), H8 median 4150 (10/10 grok), H=1 first in 10/10 paired seeds, ratio H8/H1 = 1.28 (per-seed 1.15-1.42).
- variants (n=5 per cell, pilot only): gelu 2400 vs 3200 (1.33); prenorm 3050 vs 3850 (1.26); beta2=0.98 4650 vs 6100 (1.31); causal 0/5 grok in 15k for BOTH H (so causal attention, not beta2, caused the smoke failure); emb_std=0.02: 1700 vs 1700 (ratio 1.0, effect absent in this pilot).
- surprises: emb_std=0.02 removes the H=1 advantage (and speeds both). Not in MVP stage 5 (E2) as currently defined. See PARKING_LOT / decision below.
- next:      decide the E2 variant swap, then tag prereg-v1, then stage 1

## 2026-10-10 13:55
- goal:      check Yildirim 2026 (arXiv 2603.05228) setup against ours (paper PDF + github.com/AlperYildirim1/geometric-grokking, read only, commit 10b4c90)
- findings:  token/pos embeddings use PyTorch nn.Embedding default (N(0,1), scale 1.0); NO attention mask (bidirectional); 4 heads fixed (d_head 32), no head sweep; AdamW betas (0.9, 0.999) for baselines, (0.9, 0.98) for the uniform-attention runs; wd 1.0; lr 6e-4 / 1e-4; p=113, 30% train; input [a, b, '='] and the readout is the '=' position (we use 2 tokens + mean pooling); LayerNorm is applied to the embedding before attention AND after each sublayer; no biases in Q/K/V/O/unembed (we have biases).
- implication: our new base (bidirectional, beta2=0.999, embedding std 1.0) is the same regime as theirs on the settings that matter for grokking. Differences to state in the paper: 2 vs 3 tokens, mean-pool vs '=' readout, LN placement, biases, lr 1e-3 vs 6e-4. Their uniform-attention claim is qualitative (peak accuracy, 10/10) with no paired timing comparison, and uses beta2=0.98 for that arm only.
- note:      their README has an errata for v1 (spherical rows relabeled/rerun; baselines unchanged). Cite the v2 numbers once it is posted. Re-verify when writing.

## 2026-10-10 14:00
- decision:  E2 variant swap made (see Decisions). Design frozen with tag prereg-v1 before stage 1. Stage 1 command: python -m grokkit.run mvp go 1 --workers 4 ; python -m analysis.report e1

## 2026-10-10 15:45
- goal:      stage 1 (E1): H in {1,2,4,8} x frac {.15,.25,.5} x 20 seeds, p=97
- commit:    d7e0103 (tag prereg-v1)   clean tree? y (all 240 runs: git_dirty False)
- command:   python -m grokkit.run mvp go 1 --workers 4 ; python -m analysis.report e1 --n-perm 10000
- result:    GATE B PASSED (GO). 240/240 grokked, none censored. Medians H=1/2/4/8: 15%: 8500/8200/9650/11250; 25%: 3400/3450/3700/4100; 50%: 1100/1200/1350/1350. Primary paired permutation p = 1e-4 (the floor at 10k perms), stratified log-rank z = -8.07, pooled RMST ratio H8/H1 = 1.244, per-fraction median ratios 1.32 / 1.21 / 1.23 (all significant, Holm). Trend over H: HR per doubling 0.58 [0.51, 0.67]. H2 vs H1 is ~1.06 (p=0.0065), H4 vs H1 ~1.13. Robust across thresholds t50..t99 (RMST ratios 1.26-1.33).
- caveat:    pre-registered primary only; 12 cells; one task (modular addition, p=97), one seed set; effect size 20-30%, not an order of magnitude.
- next:      stage 2 (E3: head count x head dimension) = the "why"

## 2026-10-10 17:50
- goal:      stage 2 (E3): H in {1,2,4,8,16} x d_head in {8,16,32,64,128}, d_model=128, d_ff=512 fixed, 10 seeds, p=97, 25%
- commit:    d7e0103 (prereg-v1)   clean tree? y
- result:    250/250 grokked. Cox model comparison (dAIC vs best): log2 H + log2 d_head = 0 (coef H -0.358 se 0.050; d_head +0.227 se 0.048; HR<1 = slower); log2 H alone +20.7; total attention width H*d_head alone +47.5; log2 d_head alone +50.3. In the fixed-width sweep (H*d_head=128) the two effects add: -0.358 - 0.227 = -0.585 per doubling of H.
- reading:   per the claims table: neither single-factor claim holds (H alone loses to H+d_head by 20.7; d_head alone loses by 50.3). Hypothesis C (total attention width) is not supported (dAIC 47.5). More heads slow grokking at fixed head size; larger heads speed it at fixed head count. Exploratory (not pre-registered, 10 seeds/cell): the H effect looks absent/reversed at d_head=8 and strongest at d_head 64-128; cell medians are noisy (+/- ~300 steps).
- next:      stage 3 (E5 uniform attention), then 4-6
- note:      stage 2 runs were recorded at sha 302ef5d (not d7e0103); the code is identical (only data/ and RUNLOG.md changed in between: git diff d7e0103 302ef5d -- grokkit analysis is empty).

## 2026-10-10 18:40
- goal:      stage 3 (E5): uniform attention (non-causal), H in {1,8}, 20 seeds, p=97, 25%
- commit:    dce3661 (code identical to prereg-v1)   clean tree? y
- result:    40/40 grokked. Uniform medians 2550 (H=1) and 2550 (H=8). H8/H1 RMST ratio 0.990 [0.964, 1.018], inside the [0.91, 1.10] equivalence margin (implementation check passes). Per-seed |H8-H1| median 125, p90 255, max 350 steps, signed mean -25 (no bias); only 4/20 seeds identical. Earlier same-config repeats (smoke vs E0 seeds 1000-1003) differed by 50-150 steps, so 350 is at the tail of what GPU nondeterminism amplified by training could produce; a direct repeat of 20 uniform seeds would pin down the noise floor (not run).
- uniform vs learned (paired, Holm): H=1: median ratio 0.75, p=0.0007; H=8: 0.62, p=0.0007. Order uniform < H=1 < H=8 holds.
- delay:     memorisation at ~150 steps in all arms; grok medians 2575 (uniform H1), 2550 (uniform H8), 3400 (learned H1), 4175 (learned H8). Delay (grok - mem) 2425 / 2400 / 3250 / 4050. So uniform attention SHORTENS the delay by 25-40% but does NOT remove it in this setup (Yildirim reports bypassing it, with 3 tokens and beta2=0.98 for that arm).
- reading:   claims-table row: "routing freedom orders grokking time" is allowed; "removes the delay" is not; "attention is unnecessary" is not.
- next:      stage 4 (E1b p=113 replication), stage 5 (E2 robustness)

## 2026-10-10 19:00
- goal:      stage 4 (E1b): replication on p=113, H in {1,8}, 25% data, 20 seeds
- commit:    c99b293 (code identical to prereg-v1)   clean tree? y
- result:    40/40 grokked. Medians H=1 3050, H=8 3800. Median ratio 1.25 [1.09, 1.29], RMST ratio 1.23, stratified log-rank z = -4.77, paired permutation p = 1e-4 (floor at 10k perms), Cox HR per doubling 0.58 [0.45, 0.74]. Same thresholds t50..t99: RMST ratios 1.24-1.30.
- reading:   the effect replicates on a second prime with the same size (p=97 at 25%: 1.21 median ratio, 1.25 RMST). Claims-table row "replicates on a second prime" is allowed.
- next:      stage 5 (E2 robustness, 140 runs), then optional stage 6 (E6 head removal, 100 runs)

## 2026-10-10 19:45
- goal:      stage 5 (E2): 7 recipe variants x H in {1,8} x 10 seeds, p=97, 25%
- commit:    79304ab (code identical to prereg-v1)   clean tree? y
- result:    140/140 grokked. Median ratio H8/H1 (Holm over 7 variants): base 1.30 (p_holm .032); gelu 1.32 (.021); lr=3e-3 1.29 (.032); prenorm 1.22 (.032); wd=0.3 1.38 (.021) -> effect present in 5/7. NOT detected: emb_std=0.02 ratio 1.07 [0.89, 1.18], RMST 0.99, p=.42; scale=fixed_dmodel ratio 1.07 [0.96, 1.20], RMST 1.09, p_holm .129 (same direction, not significant). Neither CI is inside the [0.91, 1.10] equivalence margin, so these are INCONCLUSIVE at n=10, not "no effect".
- observation (exploratory): both exceptions change a scale. For H=1, scale=fixed_dmodel is IDENTICAL to base (d_head=d_model); only H=8's attention-logit scale changes (1/sqrt(16)=0.25 -> 1/sqrt(128)=0.088, softer attention), and H=8 gets faster (3650 vs 4300) while H=1 does not (3400 vs 3300). With emb_std=0.02 both groups are fast (1400 / 1500). This points at attention-logit scale / softmax temperature (hypothesis D) and embedding scale as moderators. Not pre-registered as a mechanism.
- reading:   claims table: "effect absent in some -> name them; abstract says recipe-dependent". Not "robust".
- next:      stage 6 (E6 head removal, optional). Parked: dose-response over emb_std and over attention-logit scale per H.

## 2026-11-29
- goal:      pre-register stage 7 (E9, scale moderators); no training runs
- commit:    (uncommitted; to be frozen as tag prereg-e9)
- done:      PREREG_E9.md; E9_scale + MVP stage 7 (grokkit/experiments.py); analysis.report e9; scripts/calibrate_e9.py -> results/E9_init_calibration.csv (init only, seeds 1000-1019); load.py now records attn_scale_mult; make_synth plants a logit-scale-only effect for E9.
- calibration: initial RMS logit gap scales ~emb_std^2; attention is ~uniform at init for emb_std <= 0.3 (entropy 0.999 bits). mult=10.9 restores base gap at emb 0.3 (1.001x); mult=0.092 gives emb 1.0 the gap of emb 0.3 (0.092x). These two constants define the 2x2.
- check:     synthetic E9 (planted: slowdown depends on logit scale only) -> A, B, C1 significant; C2 inside equivalence margin; verdict "logit scale carries the moderation". pytest 29 passed.
- decision:  stage 6 (E6) dropped for this paper to make room (MVP.md 6a).
- next:      commit + tag prereg-e9 from a clean tree, then `python -m grokkit.run mvp go 7 --workers 4`

## 2026-11-29 14:20
- goal:      stage 7 (E9): scale moderators, 8 (emb_std, mult) cells x H in {1,8} x 20 seeds, p=97, 25%, budget 30k
- commit:    3f1f3b4 (tag prereg-e9)   clean tree? y (all 320 runs: git_dirty False)
- command:   python -m grokkit.run mvp go 7 --workers 4 (54.7 min) ; python -m analysis.report e9 ; python -m analysis.export
- result:    320/320 grokked, none censored or diverged. Confirmatory (sign-flip, 10k, Holm over 4): A slope on log10(emb) +0.108 [0.066, 0.155] (x1.11 per 10x), p_holm 4e-4; B slope on log10(mult) +0.223 [0.186, 0.259] (x1.25 per 10x), p_holm 4e-4; C1 logit-scale effect +0.283 [0.215, 0.350] (x1.33), p_holm 4e-4; C2 embedding effect -0.179 [-0.212, -0.145] (x0.84), p_holm 4e-4. Secondary C3 interaction -0.218 [-0.299, -0.139], p 3e-4.
- cells:     median ratio H8/H1 (RMST CI): base 1.23 (1.15-1.29); emb 0.3 1.06 (1.04-1.15); emb 0.1 0.95 (0.93-1.03, inside margin); emb 0.02 0.97 (0.97-1.07, inside margin); mult 0.092 1.00 (0.99-1.06, inside margin); mult 0.354 1.14; mult 2.83 1.44; emb 0.3 + mult 10.9 1.56 (1.51-1.74).
- reading:   claims-table rows: A significant > 0; B significant > 0; "C1 and C2 both significant -> both scales moderate the effect". C2 has the OPPOSITE sign to the naive embedding account: at matched initial logit scale, SMALLER embeddings give a LARGER slowdown (1.56 vs 1.23 at base logit scale; 1.06 vs 1.00 at 0.092x). So the E2 emb_std=0.02 exception is explained by attention softening: with mult=1 the slowdown is absent (inside margin) at emb <= 0.1, and softening logits alone at emb 1.0 (mult 0.092) also removes it; restoring the logit scale with small embeddings brings it back, larger. Caveat (PREREG section 7): mult also rescales q/k gradients/bias terms, so the C2 sign may reflect that rather than embedding scale per se; not tested.
- exploratory: H1 medians across B 3100/3150/3300/3600, H8 3100/3600/4050/5200: sharper logits slow H8 much more than H1. Small embeddings speed both (emb 0.02: 1700/1650).
- next:      paper draft v1 (TMLR); independent check of this reading by a second model

## 2026-11-29 16:45
- goal:      R1 revision experiment (review round 1: C2 fresh seeds, C4 generality, C6 temperature vs q/k learning rate), 360 runs, budget 30k
- commit:    07761dd (tag prereg-r1)   clean tree? y (all 360 runs: git_dirty False; untracked analysis/revision.py and logs present, not imported by training)
- pilot note (deviation, append-only): the R1p pilot (20 runs, seeds 1000-1004, runs/R1p) ran from a dirty tree (84db450*: the R1 code changes before commit). Calibration only; no pilot number enters any test. Pilot: 3-token causal readout '=' grokked 20/20 under beta2 0.999 and 0.98 (H8 ~2.3x slower). Earlier exploration showed causal alone (2-token) did not grok reliably and beta2 0.98 alone did; the R1-T arm uses 3 tokens + causal + '=' readout with our beta2 0.999.
- note:      the E2 emb_std 0.02 variant that motivated E9 was itself selected after seeing E2 (already recorded); E9 is the pre-registered follow-up.
- command:   python -m grokkit.run go R1 --workers 4 (84.8 min) ; python -m analysis.report r1 (logs/r1_report.txt) ; python -m analysis.export
- result:    360/360 grokked, none censored. Confirmatory (sign-flip 10k, Holm over 5), all p_holm 5e-4:
             R1-A fresh seeds 20-39: x1.30 [1.22, 1.37]; R1-W d_model 256: x1.31 [1.22, 1.42]; R1-T 3-token causal '=': x2.18 [2.04, 2.33];
             R1-QT temperature (T+ minus T-, q/k step matched): x0.83 [0.77, 0.90] (NEGATIVE: sharper logits at matched step give a SMALLER slowdown);
             R1-QL q/k lr (L+ minus L-, temperature fixed): x1.63 [1.48, 1.78].
- cells:     median ratio H8/H1: Q:base 1.24, T- 1.43, T+ 1.18, L- 1.13, L+ 1.79; A 1.25, A repeat 1.37; W 1.29; T 2.06.
- noise:     same-seed repeat (family A): |dt| median 250, p90 505, max 700; identical 10%; r 0.91; H8/H1 geo-mean 1.315 vs 1.297.
- reading:   claims-table row "both significant -> both temperature and the q/k learning rate moderate it; no single-factor account". Signs: the q/k learning rate carries the E9 logit-multiplier effect (L+ >> L-), and temperature at matched step goes the OTHER way. So E9's "sharper logits slow H8 more" is better described as "faster logit-space learning of W_q/W_k slows H8 more". Fresh-seed, width-256 and 3-token-causal claims allowed (not "any width", not "the Nanda et al. setup").
- post hoc:  analysis/revision.py -> logs/r1_posthoc.txt (E3 interaction model dAIC 86.5; per-d_head head effect reverses at d_head 8; E1 HR 0.584 seed-boot [0.513, 0.641]; E1-vs-E9 noise floor median 150 max 600; gate-std dynamics exploratory). logs/r1_additive.txt: additive t8-t1 per cell.
- next:      independent check of this reading; revise paper (round 1 response); round 2 review

## 2026-12-07
- goal:      paper edit: move Table 7 (t8 - t1) into Section 3; label every ratio by its estimator
- commit:    (uncommitted; on top of a739d49)   no training runs
- done:      new Section 3 paragraph "The same ratio, very different costs" + Table 3 (tab:additive; merges old Table 7 and the right panel of old Table 2): KM medians, KM median ratio, ratio of means (= RMST ratio, no censoring), geometric-mean ratio e^{dbar} with CI, t8 - t1 with CI. Old appendix Table 7 removed. Statistics section gets a "Three ratio estimators" paragraph; estimator named wherever more than one appears (abstract, intro, Sections 3, 5, 6, Tables 5/6/8 headers, Fig. 6c, Fig. recipes).
- post hoc:  analysis/estimators.py -> logs/estimators.txt (bootstrap rng 0, 10k). Geometric-mean CIs for the E1/E1b/E9 cells are new; R1 ones match R1_tests. t8 - t1 point values match logs/r1_additive.txt; CIs differ by <= 8 steps (different bootstrap draw).
- fixes:     Sec. 6 bullet said geometric-mean ratios "are 1.02" in the three equivalence cells; actually 0.98-1.02. "within about 50 steps" -> actual means 32, -48, 72. Decomposition paragraph quoted RMST ratios (L+ 1.84) next to geometric contrasts; now geometric throughout (L+ 1.83; family B 1.18 -> 1.46 unchanged).
- open:      recipe-variant paragraph compares KM-median-ratio CIs with the equivalence margin, which is defined on the RMST ratio (not changed).
- 2026-12-07 (cont.): Section 3 paragraph opens with scope "At fixed width under the base recipe". Small-embedding exception given its own paragraph in Section 6 ("The small-embedding exception"): mean t8 - t1 = 32 [-45, 105] (E9 std 0.02), -48 [-158, 75] (E9 std 0.1), -15 [-105, 80] (E2 std 0.02, re-run of seeds 0-9); per-seed |dt| up to 400 / 750; t8 > t1 in 10 (4 ties) / 7 (1 tie) of 20; std 0.3 still 272 [120, 418]. Lineage note from scratch/init-survey (Power lineage std 1.0 post-LN like ours; Nanda lineage std d^-1/2 ~0.09, no LN, untested). Also added to abstract, intro bullet, discussion, limitations. Survey's code lines still to be re-checked against raw files before submission.

## 2026-12-07 (later)
- goal:      draft pre-registration E10 (attention sharpness on actual inputs vs m*l^2 and vs the slowdown); no runs, no code
- done:      PREREG_E10.md (DRAFT, uncommitted, not tagged). 8 emb-1 cells x H{1,8} x fresh seeds 40-59 = 320 runs. Primary S = mean |scaled logit gap| on training inputs, steps 500-2000. Confirmatory P1 (d slope on log10 m*l^2), P2 (log S8 slope), P3 (b_l - b_m > 0), P4 (within-cell rank corr of D_S with d; null margin +-0.2); Holm over 4.
- blind:     window chosen from E9/R1 grokking times only (all memorised by 200, earliest grok 2300). Existing E9/R1 attention diagnostics NOT analysed; one R1 run JSON was opened to list diag keys only. Keep them closed until E10 confirmatory analysis has run.
- next:      user review of the draft; then implement diagnostics + E10_sharpness + report e10 + synthetic check; tag prereg-e10.

## 2026-12-07 (E10 code)
- goal:      implement PREREG_E10 code; no confirmatory runs
- done:      config sharp_diag / sharp_dense_until (dropped from run_id at defaults; LATE_FIELD_DEFAULTS); Attention.keep_scores; mech.sharpness + qkv_head_norms; train.py logs result["sharp"] (every eval to step 2500, then every 200) only when sharp_diag; experiments.E10_sharpness (8 cells x H{1,8} x seeds 40-59 = 320); analysis/e10.py (`report e10`): P1-P4 + Holm, secondary, per-cell table, figure, writes data/E10_sharpness.csv; make_synth plants E10 truth (SYNTH_E10_LINK); tests/test_e10.py.
- checks:    pytest 38 passed (32 old + 6 new). Sharpness logging leaves training bit-identical; all existing E1/E3/E9/R1 run ids reproduced. Synthetic (link 0.5): b_m 2.29 (planted ln10), b_l 4.58 (2 ln10), ratio 2.00, matched pairs ~0, P1-P4 all p_holm 4e-4. Synthetic null (link 0): P4 rho 0.10 [-0.06, 0.27], p 0.21.
- timing:    pilot seed 1000, 2500 fixed steps, wall time only (no outcomes looked at): overhead within noise (H8 -8%, H1 +2%).
- prereg:    tests made two-sided (as E9/R1). OPEN: P4 "no association" margin +-0.2 is rarely reachable at n=160 (synthetic true-zero CI [-0.06, 0.27]); decide before tagging.
- next:      user decision on P4 margin; commit + tag prereg-e10 from a clean tree; then `python -m grokkit.run go E10 --workers 4`.
- 2026-12-07 end of session: full handoff in HANDOFF.md (pending E10 decisions; nothing committed).

## 2026-12-08
- goal:      finalise PREREG_E10, tag, run E10 confirmatory (320 runs), report
- prereg:    user decisions: P4 margin kept at +-0.2 ("inconclusive" stated as the expected null outcome); b_l/b_m reading rule added to 5.2 and 8 ("a ratio of 1 or less contradicts the account; a ratio below 2 does not"); P1-P4 all confirmatory. DRAFT removed.
- commit:    7500f48 (paper group, 2026-12-07 edits); 38cff61 (E10 code + prereg), tag prereg-e10. pytest 38 passed on 38cff61.
- runs:      `python -m grokkit.run go E10 --workers 4`: 320/320 grokked, 0 censored, 76.9 min; all from 38cff61, clean. Latest memorisation step 250; no window truncated by grokking.
- report:    `python -m analysis.report e10` -> logs/report_e10.txt, results/E10_*. Confirmatory (Holm over 4):
             P1 slope of d on log10(m l^2) 0.264 [0.217, 0.313], x1.30 per decade, p_holm 4e-4.
             P2 slope of log S8 on log10(m l^2) 0.175 [0.153, 0.196], p_holm 4e-4.
             P3 b_l - b_m 0.812 [0.761, 0.860], p_holm 4e-4; BUT b_m = -0.185 [-0.216, -0.156] (predicted > 0; ln10 at fixed weights), b_l = 0.627, ratio b_l/b_m = -3.38.
             P4 within-cell Spearman 0.21, bootstrap CI [-0.0015, 0.396], permutation p 0.0124 = p_holm.
- secondary: matched pairs: d differences ~0 (M+ vs B0.354 0.058 [-0.034, 0.144]; M- vs B2.83 -0.078 [-0.151, -0.002], p 0.065) but log S8 differences large (-0.44, +0.46). Weight norms at step 2000: log10(|Wq||Wk|) coef on log10 l 1.26 (predicted ~2), on log10 m -0.46 (predicted ~0). log S1 slope on log10(m l^2) -0.13. P4 variants: same sign throughout (0.09-0.29); strongest window 200-1000 (0.285 [0.04, 0.50]).
- reading:   claims table. P1 row: Fig. 4c ordering replicates on fresh seeds (x1.30 per decade), and the matched-pair d results support m*l^2 as a descriptor of the slowdown. P2 row allowed as worded, but the slope is carried by l alone. P3: test passes as specified, but m moves sharpness the OPPOSITE way to the prediction (W_q/W_k norms shrink with m by more than m multiplies them), so by the pre-stated ratio rule (ratio <= 1) and the "sign opposite" row the AdamW trained-logit-scale account (step 1: settings -> logit scale ~ m l^2) is contradicted for m. P3 as worded did not anticipate b_m < 0 (a prereg design flaw: should have tested b_m > 0 and b_l > 0 separately). P4 row "significant > 0" by the frozen permutation test, but the bootstrap CI just touches 0: report as weak evidence that, within cells, a larger sharpness gap goes with a larger slowdown. Net: m*l^2 predicts the slowdown; measured attention sharpness does not follow m*l^2, so sharpness is not the route by which m*l^2 acts (at least not as mean |logit gap| in steps 500-2000).
- blind:     lifted now: E9/R1 gate_* diagnostics may be opened for exploratory comparison (labelled exploratory).
- next:      user read of results; decide what the paper's discussion says about the m*l^2 account; exploratory E9/R1 comparison.
- 2026-12-08 (cont., EXPLORATORY, post hoc): analysis/exploratory/e10_speed.py -> logs/exploratory_e10_speed.txt. Logit-speed proxy v = m*l*(|Wq|+|Wk|), steps 500-2000: H8 v ~ m^0.80 l^1.53 (l:m 1.9; H1 1.9); orders the 8 cells by d perfectly (Spearman 1.00 vs m*l^2 0.98, S8 0.38); matched pairs v 15.3 vs 15.4, 3.5 vs 2.9. Caveat: m*l is in v by construction; empirical part = |Wq|,|Wk| ~ l^0.5 m^-0.2 each. Lead for a new prereg (direct logit-velocity measurement + init-scale intervention), not a finding. Supervisor doc with reframed abstract + E10 charts: claude.ai artifact "Head count and grokking: reframed abstract and E10 results".
- 2026-12-08 (cont., EXPLORATORY): sharpness trajectories (PREREG_E10 5.3). analysis/exploratory/e10_trajectories.py -> results/exploratory_e10_trajectories.png, logs/exploratory_e10_traj.txt; e10_traj_stats.py -> logs/exploratory_e10_traj_stats.txt. Shape: S jumps from init to a peak at step 50 (H1) / 100 (H8), during memorisation, then decays through the plateau; H8 decays x3-12 to 0.3-0.8 by grokking, H1 x1.4-3 and levels off ~1-1.7. The 500-2000 window sits mid-decay. Cell-level Spearman with d: peak8 0.88 (m^0.14 l^0.35, l:m 2.6; matched pairs 2.55 vs 2.20, 3.59 vs 3.32), decay8 0.88 (l:m 0.93; matched pairs not matched), pregrok8 -0.57, window 0.38. Within-cell all weak (|rho| <= 0.24). ~7 features tried on 8 cells: forking paths; peak resolved by only 2-3 evals (every 50 steps). Candidate story: H8 overshoots at memorisation (size of overshoot ~ m*l^2-like), spends the plateau unwinding. Needs dense logging in steps 0-300 in any follow-up.

## 2026-12-11
- goal:      draft the paper's discussion rewrite after E10 (no runs)
- commit:    (uncommitted; on top of affd6e9)
- done:      main.tex: Sec. 6 post hoc m*l^2 paragraph reworded as a hypothesis; new paragraph "A fresh-seed test of the logit-scale account (pre-registered)" (E10: P1 x1.30/decade [1.24, 1.37], matched pairs 1.06 / 0.93; S8 ~ m^-0.08 l^0.27; |Wq||Wk| ~ m^-0.46 l^1.26; P3 passed but mis-specified, ratio rule -> contradicted for m; P4 0.21 [-0.001, 0.40], weak). Discussion: mechanism paragraph rewritten (account ruled out; m*l^2 descriptive only); exploratory leads paragraph (memorisation peak, logit speed; labelled as leads) with discriminating tests; methodological-lesson paragraph on P3. Limitations: m*l^2 bullet + sharpness-test bullet. Consistency: abstract last sentence, contribution 4, fig_qk (c) caption, Table 1 (+Sharpness row, total 1,710), run counts, memorisation by step 250, protocol "three later experiments", four frozen plans, appendix Freezing.
- build:     main.pdf 16 pages (was 15), no undefined refs.
- open:      supervisor doc's reframed abstract/title not applied (title still names multiplier + q/k lr); no E10 table/figure in the paper (numbers cited from logs/report_e10.txt); related_work.tex unchanged.
- 2026-12-11 (cont.): title -> "More Attention Heads Slow Grokking When Attention Logits Start Large" (also RELEASE_README.md); abstract rewritten condition-first, adapted from the supervisor doc's draft (E10 x1.30 replication + contradicted logit-scale account; two fresh-seed sets 1.30 / 1.25; 1,710 runs, four prereg plans). Wording "hardly at all when they start small" (not "only"): E10 cell B0.092 still has geo-mean ratio 1.06 [1.02, 1.09]. PDF rebuilt, 16 pages. Uncommitted.
- 2026-12-11 (cont., EXPLORATORY, post hoc): Omnigrok tie-in. Omnigrok (arXiv 2210.01117) read via web fetch: verbatim through Sec. 5.1 / Fig. 7 only (LU mechanism; t ~ ln(w0/w_c)/gamma; Fig. 7b constant-norm optimisation (alpha 0.8) "largely eliminates grokking" in the Nanda transformer, 4 heads, AdamW lr 1e-3 wd 1). Appendices B-E and conclusions NOT verified; which parameters they rescale not stated in the part read.
  analysis/exploratory/norms_omnigrok.py -> logs/exploratory_norms_omnigrok.txt, logs/exploratory_norms_runs.csv, logs/exploratory_norms_traj.csv. 1,670 runs with norm history (all except uniform-attention).
  Findings: (1) at emb std 1.0 the embedding is ~97% of the total norm (112.6 of 115.5) and decays from init close to pure weight decay (H1 base: 45 at step 1000 vs 41 pure; 19 at 2000 vs 15). (2) 8-head embeddings decay more slowly: H8/H1 emb norm 1.03 / 1.07 / 1.15 / 1.24 at steps 500 / 1000 / 1500 / 2000 (420 pairs, E9+E10+R1, emb 1.0; CIs +-0.006 on log scale), before any run groks (earliest 2300). At the base cell both head counts grok at nearly the same emb norm (median 7.36 vs 7.40), H8 ~750 steps later. qkv norm also larger for H8 (x1.45 at 2000). (3) The H8/H1 emb gap at step 2000 orders the cells by d (17 cells rho 0.89; E10 8 cells 0.88) but within cells is weak (rho 0.11 [0.004, 0.23]), like sharpness. (4) E10: unlike sharpness, the emb gap rises with BOTH m and l (E2000 = 0.10 log10 m + 0.11 log10 l, l:m 1.1; d has l:m 1.85); matched-pair emb differences have the same sign as the d differences but are not smaller than the unmatched ones; the gap saturates (~0.27) while d keeps rising (B2.83 vs L+ same gap, d 0.43 vs 0.62). (5) E9 emb std: emb starts at 2.2 / 11 / 34 / 113 and groks at 3.9 / 4.8 / 6.0 / 7.5; for std <= 0.1 there is little or no embedding norm to shed and the head-count gap vanishes; std 0.3 intermediate. Consistent with Omnigrok's small- vs large-init regimes, but C2 (emb 0.3 + mult 10.9 gives the LARGEST ratio, 1.56) is not explained by "distance to shed".
  Reading: a candidate Omnigrok-style account: the plateau at std 1.0 is largely the embedding norm decaying under weight decay; 8 heads slow that decay. Correlational; the emb norm may be a symptom of not having generalised rather than a cause. Discriminating test (E11 candidate): Omnigrok-style constraint, fix the embedding norm (or total norm) at its grokking value from step 0 or after memorisation, H in {1,8}; account predicts both grok early and the head-count gap shrinks.

## 2026-12-19
- goal:      pre-submission fixes (no runs)
- done:      Dec 11 paper work committed (d4a2dff). "Use of AI tools" statement corrected (assistants' part in methods, pre-registration drafts, m*l^2 account and R1 design now stated; "authors checked every number" removed); Freezing paragraph says the review was simulated. make_release.sh now includes PREREG_E10.md; RELEASE_README.md covers E10 (1,710 runs). PDF rebuilt, 16 pages.
- open:      author confirmation of the AI statement; embedding-init code claims re-check; release repo not yet rebuilt or pushed; author list; arXiv build.
- 2026-12-19 (cont.): corrected the down-scaled-logits claim (abstract, contribution 4, Sec. 6 bullet, limitations, related work): not "within roughly 50 steps"/"absent" but a small slowdown. m 0.092: E9 72 steps [-30, 172], geo-mean 1.02; E10 fresh seeds 160 [45, 265], geo-mean 1.06 [1.02, 1.09], RMST 1.05 [1.01, 1.09], permutation log-rank p 0.28. "Roughly 50 steps" now refers to small embeddings only.
- 2026-12-19 (cont.): embedding-init claims re-checked against raw source of 8 repos (details and commits: C:\PhD\scratch\init-survey\README.md). Power std 1.0 post-LN, Nanda std d^-1/2 no LN, reuse by Zhong and Omnigrok: all confirmed. One wording is slightly too broad (NOT yet changed): Sec. 6 "implementations derived from it use the same default with post-LayerNorm"; true of Davies and danielmamay, but Grokfast and teddykoker are pre-LN. Prieto, TransformerLens, nanoGPT not re-checked.
