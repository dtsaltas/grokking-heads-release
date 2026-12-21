# Why does one attention head grok faster than eight?

> **Reference document.** The operative plan is **`MVP.md`** (880 runs, with go/no-go gates). This file is
> the full 3,090-run design; use it for rationale and for anything promoted out of `PARKING_LOT.md`.

Research plan, pre-registered analysis, and experiment spec. Written 2026-09-29, before any
new data. **Freeze this file (git tag `prereg-v1`) after the E0 gate and before running E1.**
Changes after that go in the Deviations log (section 11), never as silent edits.

---

## 1. The paper in one paragraph

In a one-layer Transformer trained on modular addition with a fixed residual width, a single
attention head groks about 1.2 to 1.4 times sooner than eight heads. That is the one result that
was stable across all three drafts. The new paper does one thing: **establish that effect
cleanly, then find out why.** Not "capacity", not "redundant heads" as premises. Those are
hypotheses to be discriminated by experiments designed so that each hypothesis makes a
different prediction.

**Closest prior work (found by search 2026-09-29; the search is not exhaustive):** none of six recent
architecture-and-grokking papers varies head count. Two matter: **Yildirim (2026)** shows that forcing
attention to be *uniform* removes the grokking delay on modular addition (same d_model=128, d_ff=512
setup), arguing that learned data-dependent routing gives the model degrees of freedom to memorise;
and **Song & Ye (2026)** study total parameter count. That suggests a unifying account this paper can
test directly, the **routing-freedom ordering**: *uniform attention < 1 head < 2 < 4 < 8 < 16 heads*
in time to grok (E5 + E1). Each added independent softmax is more routing freedom.

Working title: *Why does a single attention head grok faster than eight?* (Alternates:
*Head count, head dimension, and the speed of grokking*; *Attention partitioning slows grokking*.)
Pick after E3, because the answer decides the title.

The most useful structural fact, and the reason this can be a clean paper: **with the same seed and
`n_heads * d_head == d_model`, H=1 and H=8 start from bit-identical weights** (same Q, K, V, O
matrices, same embeddings, same split). The only difference is how the Q/K/V/O matrices are
partitioned into heads, i.e. how many separate softmaxes there are. So the base effect is a
pure *partitioning* effect, and every hypothesis below is a statement about what partitioning
changes.

## 2. What the three drafts taught us (claims ledger)

| Claim in drafts | Status here | Where decided |
|---|---|---|
| 1 head groks faster than 8 (about 1.2 to 1.4x, p=97) | **Re-establish** with 20 paired seeds, censoring-aware stats | E1 |
| Replicates on p=113 | Re-establish | E1b |
| Monotonic in H (1<2<4<8) | **Untested in draft** (2 and 4 never contrasted; draft heatmap non-monotone at 15%) | E1 (H=1,2,4,8,16) |
| "Excess capacity" causes it | **Drop the word.** Parameters are fixed; capacity is confounded with head dimension | E3 |
| Head *dimension*, not count, governs it (v3) | **Test properly.** v3's design starved the FF layer in one cell (FF width 1, 553k params) | E3, E3b |
| "Relative to the residual stream" | Untested (d_model was fixed at 128; three levels only) | E3b |
| Temperature (1/sqrt(d_head)) is not the cause (v3) | Re-test inside the decoupled design | E4 |
| Redundant heads collapse before grokking (lottery-ticket story, v1) | Single seed, correlational. **Do not claim** unless E6 supports | E6, E9 |
| "Pruning" critical heads does not hurt / speeds grokking (v3) | It was *freezing*, which protects heads from weight decay. **Redo as removal** | E6 |
| Critical-head identity consistent across runs (v1) | Suspicious (permutation symmetry). v3 found it unstable. **Drop**, report counts not identities | E9 |
| Dropout speeds H=8, kills H=1 (v3) | Possibly mask-averaging noise, not "competition". **Decompose** | E7 |
| Uniform attention removes the grokking delay (Yildirim 2026, not in drafts) | **Replicate in this setup and use as an anchor** | E5 |
| Head-count effect is specific to modular addition / Fourier circuits | **Untested.** Add a non-commutative task (S5, used by Yildirim as a negative control) | E8p, E8 |
| "Attention is necessary" (MLP/RNN fail, v1) | **Out of scope.** Contradicted by v2 (MLP groks 10/10); tuning artifact | none |
| "Capacity-data inversion", "critical threshold near 25%" | Not supported by any heatmap. **Drop** | none |
| Causal ordering from temporal precedence | Correlation. **Drop** | none |

## 3. Hypotheses and what each predicts

All hypotheses are about the same measured quantity: time to stable 99% held-out accuracy.

| ID | Hypothesis | Mechanism sketch | Discriminating prediction |
|---|---|---|---|
| **A** | **Partitioning per se** | One softmax over a 128-dim value vector gates the whole representation at once; eight independent gates must be coordinated by W_O | Slowdown persists at every fixed `d_head` and grows with H even when H·d_head varies. E3 rows differ, columns do not |
| **B** | **Small head dimension** | Rank of each head's QK^T is at most d_head; a Fourier-sparse pattern with several frequencies fits a 128-dim head but is squeezed into 16 dims. Theory for other tasks: Amsel, Yehudai and Bruna (ICLR 2025), "Quality over Quantity in Attention Layers: When Adding More Heads Hurts" | Time depends on `d_head` only: E3 columns differ, rows are flat |
| **C** | **Total attention width relative to d_model** | It is H·d_head/d_model that matters (v3's claim) | Time depends on H·d_head (E3 anti-diagonals equal); E3b shows scaling with d_model |
| **D** | **Softmax temperature** | 1/sqrt(d_head) makes small heads sharper or flatter | Effect vanishes or reverses when the scale is fixed across H (E4) |
| **E** | **Optimiser recipe** | Effect exists only near (lr, wd, betas) used | H=8's best (lr, wd) closes the gap (E2, E2b) |
| **F** | **Competition among head circuits** | Multiple heads build partial solutions that interfere until weight decay prunes them | Removing heads **early** in H=8 training speeds it toward H=1; removing **late** does not; removing *random* heads works as well as choosing (E6) |
| **G** | **Dropout noise averaging** (E7 only) | Independent attention masks per head average out; a shared mask cannot | Shared-mask dropout loses H=8's benefit |
| **I** | **Routing freedom** (Yildirim 2026 extended) | Learned data-dependent attention lets the model memorise; each extra independent softmax adds routing freedom | Ordering uniform < H=1 < H=2 < ... < H=16 (E5 + E1). Under uniform attention H=1 and H=8 are *identical by construction* (an implementation check, not evidence); the informative part is the uniform-vs-learned gap and whether it is monotone in H |
| **H** | **Signal dilution / redundancy** | Heads learn near-copies, so gradient signal per head is small | Diagnostics: high gate-correlation across heads, few active gates, precede slow Fourier onset (phases, E9) |

These are not mutually exclusive. The decision table in section 7 says what each outcome means for the paper.

## 4. Fixed setup (all experiments unless stated)

Matches the drafts' description: single-layer decoder-only Transformer, two-token input `[a, b]`
(no `=` token), learned absolute positions, post-residual LayerNorm after attention and after the
FF block, mean-pooled readout, `d_model=128`, `d_ff=512`, **223,457 parameters** (checked in
`tests/test_model.py`). AdamW, lr 1e-3, weight decay 1.0, full batch. p=97 (p=113 in E1b).
Training fractions 15 to 50%, primary fraction **25%**.

Why 25% as primary: no censoring in any draft, about 1.3x effect in every draft, and runs are
~3x cheaper than 15%. Chosen before seeing any new data.

**Measurement protocol (identical everywhere).** Full evaluation every 50 steps (drafts: 100).
- `grok_step`: first eval of a run of 3 consecutive evals with held-out acc >= 0.99. A single-eval blip never counts.
- Also recorded: `t_mem99` (train acc >= 0.99), `t50/t90/t95/t99` (first held-out crossing).
- A run that has not grokked by `max_steps` is **right-censored**, never dropped, never ranked at the cap.
- Every 200 steps: embedding Fourier concentration; per-head attention-gate std/mean, gate-map Fourier concentration, cross-head gate correlation; per-head and per-component weight norms every eval.

**Seed semantics.** `seed` sets both the train/test split and the init. Same seed means same split
and (when H·d_head = d_model) identical initial weights across head counts. Splits are nested across
fractions. All contrasts are **paired by seed**.

## 5. Order of operations, gates, and stop rules

### 5.0 Before anything: smoke test on the GPU machine
`scripts/smoke.sh`. The training code has **never been executed** (authoring sandbox had no torch);
the stats code has been validated on simulations. The smoke test runs the model tests, a tiny
end-to-end run, and a 4-worker throughput probe. Fix anything it finds before E0.

### 5.1 E0 pilot (seeds 1000+, kept out of confirmatory seeds)
Purpose: check that the new implementation is in the same regime as the drafts, and pick defaults
for choices the drafts did not record (section 9). **Gate, all three must hold:**
1. every base-recipe run groks within budget;
2. both medians land in [1,000, 8,000] steps (drafts: about 3.1k for H=1, about 4.0k for H=8 at 25%);
3. H=1 median < H=8 median.

If a gate fails: do **not** search for a recipe that produces the effect. Look at the variant arms
to see which unrecorded choice matters, decide the default from *the drafts' description*, log it in
section 11, and rerun E0. If the effect is absent under every defensible recipe, that is itself the
paper's first finding and the plan changes (section 10). E0 data is never pooled with E1.

### 5.2 Freeze
Commit code + this file, `git tag prereg-v1`. From here, analysis scripts and section 6 are locked.

### 5.3 Tiered execution (each tier is a stopping point)

| Tier | Experiments | Runs | Why |
|---|---|---:|---|
| **1** | E0, E8p, E1, E5, E3, E6 | 1,280 | Effect, routing-freedom anchor, its cause space, and the causal intervention. Enough for a paper |
| **2** | E1b, E4, E7, E2, E8 | 1,480 | Robustness, temperature, dropout decomposition, recipe sensitivity, second task |
| **3** | E3b, E2b | 330 | Scaling with d_model, hyper-parameter tuning fairness |

Run counts are printed by `python -m grokkit.run list` (3,090 total). Run **E8p right after E0**: it is a
20-run pilot (seeds 1000+) that tells you whether this model groks S5 at all and sets `S5_BUDGET`. See section 8 for the time budget.

## 6. Pre-registered analysis plan

**Primary endpoint:** `grok_step` (right-censored at `max_steps`).

**Confirmatory tests (one test each, alpha = 0.05 two-sided, no correction between them):**
- **P1 (E1):** H=8 vs H=1, all six fractions, stratified log-rank z, *paired-permutation* p (labels shuffled within seed x fraction blocks; exact under the null, no tie assumptions, which matters because step times are on a 50-step grid).
- **P2 (E1b):** same on p=113. Replication is "same direction and RMST ratio within the E1 CI".
- **P3 (E3):** Cox model comparison by AIC across covariate sets {log H}, {log d_head}, {log H·d_head}, {log H·d_head/d_model}, and combinations. A winner needs **ΔAIC > 10** over the next-best model **and** the same winner in E3+E3b pooled.
- **P4 (E6):** `keep1-random@1000` vs control (paired, seed-matched).
- **P5 (E7):** shared vs independent attention-dropout mask at H=8, p=0.1.
- **P6 (E5):** ordering of uniform-attention vs H=1 vs H=8 learned attention (paired, seeds 0 to 19). The H=1 vs H=8 identity under uniform attention is an *implementation check* (expected: identical grokking steps up to a few evals of float error), not a test.
- **P7 (E8, second task):** H=8 vs H=1 on S5, stratified by fraction, **two-sided, no directional prediction**. The sign is the finding; a reversal would be reported as such.

**Effect sizes** always reported alongside p: ratio of KM medians with bootstrap CI (2,000 resamples of runs), ratio of restricted-mean survival times (RMST, to the smallest budget in the stratum), Cox HR with 95% CI.

**Secondary/exploratory** (all other contrasts): Holm-adjusted within family, labelled exploratory.
Family definitions are in `analysis/report.py`. A 10-seed paired permutation test cannot give p below
about 0.002, so any experiment with many Holm-corrected contrasts uses 20 seeds (E1, E1b, E2, E6, E7).

**"No effect" claims** need equivalence, not non-significance. Smallest effect of interest: **10%**
(ratio 1.10). A null is claimed only if the 95% CI of the RMST ratio lies inside [0.91, 1.10];
otherwise the honest statement is "inconclusive at n=..." (the v3 draft's headline rested on a non-significant B-vs-C test at n=10).

**Threshold robustness:** P1 repeated with t50, t90, t95, t99. The main claim must hold at all of them.

**Exclusions:** none for outcome. Diverged runs (non-finite loss) are counted and reported. In E6,
seeds whose grokking began before removal are excluded from both the arm *and* its control (their
pre-removal trajectory is identical), and the count is reported.

**Nothing is tuned on confirmatory seeds.** E0 seeds (1000+) are the only ones used to choose defaults.

## 7. Experiments and decision table

| Exp | Question | Design | Runs | Budget |
|---|---|---|---:|---|
| **E0** | Is the implementation in the drafts' regime? | H in {1,8} x 10 seeds at 25% + 5 recipe variants x 5 seeds | 70 | 15k |
| **E1** | How big, how robust, how monotonic is the effect? | H in {1,2,4,8,16} x 6 fractions x 20 seeds, p=97 | 600 | 12 to 30k |
| **E1b** | Does it replicate at p=113? | H in {1,8} x 6 fractions x 20 seeds | 240 | same |
| **E2** | Does it survive recipe changes? | 18 one-factor variants (activation, causal, LN placement, betas, init, scale, FF width, d_model, lr, wd) x H in {1,8} x 20 seeds | 720 | 30k |
| **E2b** | Does tuning close the gap? | lr x wd (3x3) x H in {1,8} x 5 seeds | 90 | 30k |
| **E3** | Head count vs head dimension vs total width | H in {1,2,4,8,16} x d_head in {8,16,32,64,128} x 10 seeds, d_model=128, **d_ff fixed 512** | 250 | 20k |
| **E3b** | Absolute or relative to d_model? | d_model in {64,256} x H in {1,4,8} x d_head in {8,16,32,64} x 10 seeds | 240 | 20k |
| **E4** | Is it temperature? | (H,d_head) in {(1,16),(1,128),(8,16),(8,128)} x scale in {1/sqrt(dh), 1/sqrt(d_model), 1/dh} x 10 seeds | 120 | 20k |
| **E5** | Anchor: does forcing uniform attention remove the delay, and is head count then irrelevant? | H in {1,8} x {uniform causal, uniform non-causal} x 20 seeds (compare with E1 seeds 0 to 19 at 25%) | 80 | 15k |
| **E8p** | S5 pilot: does this model grok S5; is uniform attention viable? | H in {1,8} x {learned, uniform} x 5 seeds (1000+), 30% data | 20 | 60k |
| **E8** | Second task: does the head-count effect hold on non-commutative S5? | H in {1,2,4,8} x {30%, 50%} x 20 seeds. **Budget is a placeholder until E8p** | 160 | 60k (set from E8p) |
| **E6** | Is it interference? Head **removal** mid-training | H=8, 13 arms (keep 1/4/7 heads; random / by norm / by ablation; t0 in {0,500,1000,2000}) x 20 seeds | 260 | 15k |
| **E7** | Dropout: competition or noise averaging? | H in {1,8} x {none, attn 0.1/0.2 independent vs **shared mask**, residual 0.1} x 20 seeds | 240 | 40k |
| phases | Where does the delay live? | analysis of E1 (25%) logs: memorisation, Fourier onset, cleanup | 0 | n/a |
| mech | Which heads matter, over time, across many seeds? | analysis of E1 checkpoints: ablation drops, uniform-attention accuracy, gate structure | 0 | n/a |

E3's anti-diagonal (H·d_head = 128) *is* the original fixed-width sweep, so it doubles as a
replication inside the new grid. Cells with H·d_head > 128 add attention parameters but do not touch
d_ff (the v3 design's flaw).

**How to read E3** (paper's central table):

| E3 outcome | Meaning | Title direction |
|---|---|---|
| time tracks d_head; flat across H | B: small heads are slow | "...head dimension governs..." then E3b: absolute or relative to d_model, E4 rules out temperature |
| time tracks H·d_head | C: total attention width | "...total attention width..." |
| time tracks H at fixed d_head | A: partitioning itself | "...the number of independent softmaxes..." then E6/mech decide interference vs dilution |
| interaction / none of the above | Multiple factors | Report the surface honestly; no single-factor title |

**How to read E5:** uniform attention groks much faster than H=1 learned, and H=1 is faster than H=8: the
routing-freedom ordering holds, and the paper's story becomes "learned routing slows grokking, and head
count is one way of adding routing freedom." Uniform attention *not* faster than learned: Yildirim's effect
does not carry to this setup; report it and drop hypothesis I. (Uniform attention with causal masking and
learned positions can still order the two tokens, so it is not a bag of tokens; E5 also runs non-causal for a
closer replication.)

**How to read E8 (S5):**

| E8 outcome | Meaning |
|---|---|
| more heads slower, as on Z_p | The cost of partitioning is not specific to the abelian Fourier circuit |
| no effect (inside the [0.91, 1.10] margin) | The effect belongs to the Fourier solution; the paper says so and E3/E6 are scoped to modular addition |
| more heads **faster** | The sign depends on whether the task needs richer routing (coset structure); the strongest and most interesting version of the paper |

Caveat: Yildirim uses S5 as a negative control for the *spherical constraint* (which fails on S5 because it is
non-commutative and needs coset structure); I did not find what uniform attention does on S5. E8p includes
uniform arms so we learn that here rather than assume it. Our S5 input is two tokens `[a, b]` (no `=` token),
unlike Yildirim's three, so numbers are not comparable to theirs.

**How to read E6:**
- Early removal (t0 <= 500) recovers most of the H=8-to-H=1 gap, late removal (2000) does not, random keep = informed keep: **F (interference, early)** supported.
- Removal never helps: interference is **not** the mechanism; the effect is set by the architecture's partitioning, not by heads present during training.
- Only "keep strongest" helps: head *quality* matters (selection, lottery-ticket-like); random keeps failing is informative.
- `keep7-random` and `keep7-abl_low` (removes the strongest head) are negative controls: they should not help.

**How to read E7:** shared and independent masks equal at H=8 means noise averaging (G) is *not* why
dropout helps H=8; a gap means it is.

## 8. Compute plan

Everything is a tiny model trained full-batch on ~1.4k to 4.7k examples with sequence length 2, so
it is **kernel-launch-bound, not FLOP-bound**. A 4090 will be mostly idle per process, which is why
the runner uses several worker processes on one GPU.

**Upper bound** on steps (all runs to budget): 76.6M (E8 and E7 dominate; E8's budget is a placeholder). **Realistic** is much lower because runs stop
at grokking. Using the drafts' medians (about 9k/5.5k/3.2k/2.3k/1.5k/1.1k steps at 15 to 50%), E1 is
about 2.5M steps, E3 about 0.9M, E6 about 0.9M, so **Tier 1 is roughly 4.5M steps**.

**I have not measured step time** (no GPU here). `scripts/smoke.sh` prints ms/step for 1 and 4
workers; extrapolate from that before committing to all tiers. Rule of thumb to sanity-check it: at
~5 ms/step, Tier 1 is about 6 h serial, so roughly 1.5 to 2.5 h with 4 workers. If throughput is worse than
that, options in order of effort: more workers (watch CPU cores, not GPU); `torch.compile` on the model; batching seeds
with `torch.func.vmap`/`stack_module_state`; reducing seeds only in Tier 3.

Slow tail: E2 (lr=3e-4), E7 (H=1 with attention dropout probably never groks, so 40k steps each), and E1 at 15%
dominate the budget; run them last within their tier.

Storage: about 100 KB per run JSON, about 0.9 MB per checkpoint; E1 saves ckpts only at 25% (about 0.5 GB).

## 9. Unknowns inherited from the drafts (check against the old code if you find it)

The papers do not record these; I chose defaults and E0/E2 vary each one:

| Choice | Default here | Why it matters |
|---|---|---|
| Activation | ReLU | `nn.TransformerEncoderLayer` default; drafts silent |
| Causal mask | **off** (bidirectional) | Changed 2026-10-10 from "on". The old script `grokking_exp8.py` is non-causal. Causal is the E0/E2 variant `causal` |
| AdamW betas | (0.9, 0.999) | Changed 2026-10-10 from (0.9, 0.98). AdamW default, as in `grokking_exp8.py`. With causal + 0.98 the H=1 smoke runs (4 seeds) did not grok in 15k steps. 0.98 is the E0/E2 variant `beta2=0.98` |
| Embedding init std | 1.0 (`nn.Embedding` default) | Interacts with post-LN scale |
| Attention dropout / residual dropout | attention (E7 tests both) | v2/v3 dropout type unclear |
| LayerNorm eps, bias terms | PyTorch defaults, bias on | Only param count verified (223,457, exact) |
| S5 setup vs Yildirim | 2 tokens `[a,b]`, no `=` token, p=120, 30%/50% data | Their S5 is a 3-token sequence at 30% data; ours differs, so compare qualitatively only |
| Seed handling in old code | unknown | v1's "critical heads consistent across runs (not shown)" suggests shared seeds; here seeds are explicit and paired |
| v2 Figure 1 shows Transformers at 2,120 steps labelled "15%" | unresolved | Possibly a different fraction; irrelevant to new data |
| MLP grokked 10/10 in v2, 0/5 in v1 | unresolved | Out of scope; do not cite either |

## 10. If the pilot or E1 says the effect is not there

Three possible situations, each still publishable:
1. **Recipe-specific effect** (E0/E2 show it exists only for some choices): the paper becomes "a recipe-sensitive head-count effect in grokking", a caution paper, with E2/E2b as the core.
2. **Smaller than the drafts** (RMST ratio CI includes 1.05 but not 1.0): report the honest size; E3 still tells what drives it.
3. **Absent** in the new implementation: then something in the drafts' code differed from the description; look for it (section 9) before any other work.

## 11. Deviations log

*(empty; append date, what changed, why, and whether any confirmatory data had been seen)*

## 12. Paper skeleton (fill from results, in this order)

1. **Introduction**: the effect, the confound problem (fixed d_model forces a head-dimension change), what we do.
2. **Setup**: architecture, seed pairing (identical initial weights across H), measurement protocol, censoring.
3. **The effect** (E1, E1b): Fig 1 (KM curves, median vs data, ratio CI); Table 1 (per-fraction contrasts with Holm).
4. **It is not the recipe** (E2, E2b, E4): forest plot of ratios by variant; temperature.
5. **Head count versus head dimension** (E3, E3b): the grid heatmap and model-comparison table. *This is the paper's central figure.*
5b. **Routing freedom and a second task** (E5, E8): the ordering uniform < 1 head < 8 heads, and whether S5 agrees.
6. **Where the delay lives** (phases, mech): memorisation time is unchanged or not; Fourier onset; gate structure.
7. **Interventions** (E6, E7): removal vs control timeline; dropout decomposition.
8. **Discussion / limitations**: one task, one layer, two primes; what is and is not established.

Related work to cover (from the drafts' gaps): Power et al. 2022; Nanda et al. 2023; Gromov 2023 (grokking without attention); Zhong et al. 2023 (Clock and Pizza); Varma et al. 2023 (memorisation vs generalisation circuit efficiency, closest to the interference story); Liu et al. 2023 (Omnigrok); Thilak et al. 2022 (slingshot); Merrill et al. 2023. Also **Amsel, Yehudai and Bruna 2025** (ICLR), *Quality Over Quantity in Attention Layers: When Adding More Heads Hurts*: at fixed parameter count (H = d/r), more heads of lower rank can reduce accuracy; nearest-neighbour and in-context regression tasks, not grokking. Also (found by search, verified on arXiv abstract pages 2026-09-29): **Yildirim 2026**, *The Geometric Inductive Bias of Grokking: Bypassing Phase Transitions via Architectural Topology* (arXiv 2603.05228; uniform attention and spherical topology remove the delay; S5 as negative control) and **Song & Ye 2026**, *Model Capacity Determines Grokking through Competing Memorisation and Generalisation Speeds* (arXiv 2605.09724; total parameter count). Re-check both for newer versions and search Google Scholar for "number of heads" + grokking before submission.

## 13. Pitfalls this plan is built to avoid (from the three drafts)

- "Every comparison significant" when only 1-vs-8 was tested. Now all pairs and a trend, with families defined in advance.
- Interpreting a non-significant test as equivalence. Now an explicit margin.
- Parameter-matching that starved a cell (FF width 1). Now d_ff is fixed and only attention width varies.
- "Pruning" that was really freezing. Now removal (zero output, zero gradient) against random and negative controls.
- Multiple seeds sharing state. Seeds are explicit, and split and init are recorded in every run's config.
- Two papers with different thresholds (0.9 vs 0.99), seeds, and MLP results. One threshold, one protocol, all thresholds reported as robustness.
- Analysis choices made after seeing outcomes. Confirmatory tests fixed above; everything else is labelled exploratory.
