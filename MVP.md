# MVP: first paper, fastest defensible route

**This is the operative document. `PLAN.md` is the full reference (3,090 runs); do not run it. Do not
add anything here without following section 6.** Target: an arXiv-ready draft your supervisor can
review, built to survive TMLR review (TMLR asks one thing: *are the claims supported by the evidence?*).

## 1. What the paper is

> **A single attention head groks modular addition faster than eight (about 1.2 to 1.4x in the earlier drafts),
> and this paper shows how robust that is and what it depends on.**

Four findings, each backed by exactly one stage below:

| # | Finding | Stage | Figure |
|---|---|---|---|
| 1 | The effect exists, with proper stats (paired seeds, censoring-aware, 3 data fractions, 4 head counts) | 1 | Fig 1 |
| 2 | What it depends on: head count vs head dimension, with the feedforward layer held fixed | 2 | **Fig 2 (central)** |
| 3 | Anchor: forcing uniform attention removes the delay (as Yildirim 2026 found), so learned routing is where the cost lives | 3 | Fig 3 |
| 4 | It is not a recipe artifact and replicates on a second prime | 4, 5 | Fig 4 |
| (5) | Optional: removing heads early vs late | 6 | Fig 5 |

Not in the MVP, on purpose (see `PARKING_LOT.md`): S5, dropout, scaling d_model, hyper-parameter grids,
mechanistic probes. Each is a separate follow-up, not a gap.

## 2. Gates: when to stop

Three decisions, all computed by the report scripts (they print the verdict), so there is nothing to argue about afterwards.

| Gate | After | Pass condition | If it fails |
|---|---|---|---|
| **0** | `python scripts/smoke.py` | every test passes; ms/step printed | paste the output to Claude; fix; do not proceed |
| **A** | stage 0 (E0 pilot) | all base runs grok, medians in [1k, 8k], H=1 faster, **>= 7/10 paired seeds**, ratio >= 1.10 | diagnose with the printed variant arms. Do **not** tune until the effect appears. Log the change in `RUNLOG.md` |
| **B** | stage 1 (E1) | primary paired-permutation **p < 0.05**, pooled RMST ratio **>= 1.10**, **>= 2 of 3** fractions individually significant, same direction | **STOP. Drop this line of inquiry.** Write the result in `RUNLOG.md` (a clean null is worth a paragraph, not a paper). Stages 2 to 6 are not run |
| **C** | stage 2 (E3) | no pass/fail; E3 decides the title and which claims in section 4 you are allowed | n/a |

Gate B is the only real go/no-go. Everything before it is cheap; everything after is conditional on it.

## 3. Stages (run in this order; each is resumable)

```
python scripts/smoke.py                                   # gate 0
python -m grokkit.run mvp list                            # stages, run counts, how many are done
python -m grokkit.run mvp go 0 --workers 4  &&  python -m analysis.report e0      # gate A
git tag prereg-v1                                          # FREEZE code + MVP.md + PLAN.md before stage 1
python -m grokkit.run mvp go 1 --workers 4  &&  python -m analysis.report e1      # gate B
python -m grokkit.run mvp go 2 --workers 4  &&  python -m analysis.report e3      # gate C
python -m grokkit.run mvp go 3 --workers 4  &&  python -m analysis.report e5
python -m grokkit.run mvp go 4 --workers 4  &&  python -m analysis.report e1b
python -m grokkit.run mvp go 5 --workers 4  &&  python -m analysis.report e2
python -m grokkit.run mvp go 6 --workers 4  &&  python -m analysis.report e6      # optional
python -m analysis.export                                  # per-run CSVs into data/ (commit these)
```

| Stage | Experiment | Runs | Expected steps* | What it decides |
|---|---|---:|---:|---|
| 0 | E0 pilot (seeds 1000+, never reused) | 70 | 0.25M | gate A; defaults |
| 1 | E1: H in {1,2,4,8}, fractions {15,25,50}%, 20 seeds | 240 | 1.2M | **gate B**; Fig 1 |
| 2 | E3: H in {1,2,4,8,16} x d_head in {8,16,32,64,128}, 10 seeds | 250 | 0.9M | the "why"; Fig 2 |
| 3 | E5: uniform attention, H in {1,8}, 20 seeds | 40 | 0.05M | routing anchor; Fig 3 |
| 4 | E1b: p=113, H in {1,8}, 25%, 20 seeds | 40 | 0.14M | replication |
| 5 | E2: 7 recipe variants (base, gelu, emb_std=0.02, prenorm, scale=fixed_dmodel, lr=3e-3, wd=0.3) x H in {1,8} x 10 seeds | 140 | 0.5M | robustness; Fig 4 |
| 6 | E6: 5 head-removal arms, 20 seeds | 100 | 0.35M | optional mechanism; Fig 5 (dropped 2026-11-29, see 6a) |
| 7 | E9: scale moderators, 8 (emb_std, mult) cells x H in {1,8} x 20 seeds (`PREREG_E9.md`) | 320 | ~1.2M | is the slowdown an init artifact; replaces E2 exploratory notes |
| | **Total** | **880** | **~3.4M** | worst case 17M if nothing groks early |

\*From the drafts' medians. **Measured speed is unknown** until `smoke.py` prints ms/step. Hours = steps x ms/step / 3.6e6 / effective workers
(at 5 ms/step, 3.4M steps is about 4.7 h serial, about 1.5 to 2.5 h with 4 workers). Check `nvidia-smi`: if the GPU is not busy, add workers; if CPU is the limit, stop adding.

## 4. What you are allowed to claim (decided by results, written before seeing them)

| Result | Claim you may make | Claim you may NOT make |
|---|---|---|
| Gate B passes | "Under this protocol, 1 head groks X times faster than 8 (CI), across 3 data fractions" | "More heads cause slower learning in general" |
| E3: dAIC > 10 for `log d_head` over `log H` | "Time tracks head dimension, not head count" | "capacity", "redundancy" |
| E3: dAIC > 10 for `log H` at fixed d_head | "Time depends on the number of independent softmaxes" | "head dimension is irrelevant" unless CI inside [0.91, 1.10] |
| E3: no model wins by 10 | "head count and head dimension are not separable here"; report the surface | any single-factor title |
| E5: uniform < H=1 < H=8 (paired, significant) | "Routing freedom orders grokking time" | "attention is unnecessary" |
| E5: uniform not faster | "Yildirim's uniform-attention speedup did not carry to this setup" | the routing story |
| E2: effect in all 7 variants | "robust to these recipe changes" | "robust" without the list |
| E2: effect absent in some | name them; the abstract says "recipe-dependent" | hide them |
| E0 pilot: causal attention did not grok in 15k steps (0/5 at H=1 and H=8) | "with causal masking neither head count grokked within 15k steps" (state the budget) | anything about head count under causal masking |
| E6 shown | "early removal recovers K% of the gap" | "lottery tickets", "winning heads" |
| Any null | "no effect within [0.91, 1.10]" only if the CI is inside; otherwise "inconclusive at n=..." | "no effect" |

## 5. Git: what gets committed, when

```bash
git init && git add -A && git commit -m "Code, plan, MVP: pre-data"      # once, before anything runs
git tag prereg-v1                                                       # after gate A, before stage 1
# after each stage:
python -m analysis.export                                               # writes data/<EXP>_runs.csv
git add data results RUNLOG.md && git commit -m "stage N: <one line result>"
git tag data-stageN
# when you have a draft:
git tag paper-draft-v1                                                  # send THIS to your supervisor
```

- **Commit:** code, `MVP.md`, `PLAN.md`, `data/*.csv` (small), `results/*` (tables, figures), `RUNLOG.md`, `paper/`.
- **Never commit:** `runs/` (raw histories, ~100 MB). Back it up as one zip when you finish; deposit it (Zenodo/OSF) when you post to arXiv.
- Every run records the **git sha and whether the tree was dirty**; `python -m analysis.export` flags runs that came from different or uncommitted code. Run experiments from a clean tree.
- Reports regenerate from `data/*.csv` alone (`--runs nowhere`), so the repo is enough to reproduce every table and figure.
- **One branch (`main`) plus tags.** No feature branches for a first paper.
- **Log every session in `RUNLOG.md`** (template inside): date, command, sha, one line of what you saw. This is what keeps you oriented after a break.

## 6. Scope rules (how not to get lost)

1. **A new idea goes in `PARKING_LOT.md` with the date, and you keep going.** You do not run it. That includes ideas that come from reading results.
2. **Only experiments in the section-3 table are run before the first draft.** Adding one requires writing here (a) the hypothesis it tests, (b) which claim in section 4 it supports, and (c) what you are dropping to make room. If you cannot answer all three, it is parked.
3. **Gate B is final.** A fail is not "let me try one more recipe".
4. **Analysis is frozen at `prereg-v1`.** Anything computed after seeing data that is not in the report scripts is labelled *exploratory* in the paper.
5. **Time-box:** if the stage table is not finished 10 days after gate B, write the paper with what exists and scope the claims down (section 4 makes that easy).
6. **No new figure types.** The five figures above are the paper.

### 6a. Additions after the first draft (rule 2)

**2026-11-29, stage 7 (E9, scale moderators), promoted from `PARKING_LOT.md`.**
(a) Hypothesis: the H=8 slowdown depends on the initial attention-logit scale, and embedding scale acts
only through it (`PREREG_E9.md` section 3). (b) Claim supported: it replaces the exploratory E2 remark
("both exceptions change a scale") with a confirmatory result, and it answers the reviewer question of whether
the effect is an artifact of emb_std = 1.0 (section 4 rows for E2; full claims table in `PREREG_E9.md`
section 6). (c) Dropped to make room: stage 6 (E6 head removal) is not run for this paper.

## 7. Timeline (targets, assuming compute is not much slower than the estimate)

| Day | Work |
|---|---|
| 0 | `smoke.py`, stage 0, gate A. Commit, tag `prereg-v1` |
| 1 | Stage 1, gate B (go/no-go), export, commit |
| 1 to 2 | Stages 2 and 3; read E3 and write the title/claims from section 4 |
| 2 to 3 | Stages 4 to 6 run in the background while you write Setup and Methods |
| 4 to 7 | Fill Results/Discussion from `results/`; figures already generated; related work from `PLAN.md` section 12 |
| 8 to 10 | Tighten, send `paper-draft-v1` PDF to your supervisor |

## 8. Paper skeleton (about 8 pages + appendix)

1. Introduction (the effect; the fixed-width confound; contribution list = the four findings)
2. Setup (architecture, 223,457 params, identical initial weights across H, measurement protocol, censoring, stats)
3. The effect (stage 1; Fig 1, Table 1)
4. Head count vs head dimension (stage 2; **Fig 2**, model-comparison table)
5. Routing anchor (stage 3; Fig 3) and optional removal (stage 6; Fig 5)
6. Robustness and replication (stages 4, 5; Fig 4)
7. Related work (Power 2022; Nanda 2023; Gromov 2023; Zhong 2023; Varma 2023; Yildirim 2026; Song and Ye 2026; **Amsel, Yehudai and Bruna, ICLR 2025: at fixed parameters, more lower-rank heads can hurt**, the closest theory for the head-dimension story, not about grokking)
8. Limitations (one task, one layer, two primes, small models) and conclusion

## 9. Before you post to arXiv / submit

- **Send your supervisor the PDF first.** arXiv posts are permanent (a withdrawn paper stays listed), so get sign-off before posting, not after. Settle **authorship and affiliation** with them (the earlier draft listed "Graduate School of Advanced Studies, Dublin" with an `@nscc.ca` email; confirm what is right).
- **arXiv endorsement:** new submitters to cs.LG often need an endorsement; your supervisor can usually provide one. Check arXiv's current policy early, not on submission day.
- **TMLR** is double-blind via OpenReview with its own LaTeX style; arXiv preprints are generally allowed, but check the current author guidelines. Prepare an anonymised code link (anonymous repository or supplementary zip) and keep names out of the repo and the PDF for submission.
- Re-verify the two 2026 citations and search Google Scholar for "number of heads" + grokking once more right before submitting.
- Include: the exact commit tag, the `data/*.csv`, the unfrozen choices (`PLAN.md` section 9), and every variant that was run, including those that did not work.
