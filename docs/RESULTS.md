# Results summary

Gram Anchoring and CKA for LLM Post-Training (CPSC 4880). Final numbers, 2026-12-12: every run is trained and evaluated.
Full tables: `results/experiments/main/report.md`, `results/experiments/main/addendum.md`,
`results/experiments/dip/report.md`.

## Storyline

1. A CKA anchor to the frozen base model does not reduce forgetting relative to plain SFT at matched learning.
2. Balancing the CKA weight dynamically against the task loss does not help either.
3. Plain SFT's general-knowledge scores drop during the first epoch and recover in the second. A controlled
   experiment shows the recovery is caused by the data repeating, not by the learning-rate schedule.
4. Future work: anchoring on pretraining text (`cka_pt`) gives positive initial results.

## Experimental setup

### Model, data and optimisation

- **Model:** OLMo-2-0425-1B (base checkpoint), full fine-tuning (no adapters), 16 transformer blocks.
- **Data:** the OLMo 2 Tülu 3 SFT mixture, 859,812 conversations for training and 2,000 held out for
  validation; tulu chat template, loss on assistant tokens only, sequences up to 4,096 tokens.
- **Recipe:** Ai2's recipe for OLMo-2-0425-1B-SFT. AdamW (β 0.9/0.999, ε 1e-8, no weight decay), peak lr
  3e-5 unless stated, linear decay with 3% warm-up, gradient clipping 1.0, bf16, effective batch 128
  (8 micro-batches of 16), 2 epochs = 13,434 optimizer steps (about 1.05B tokens).
- **Controlled:** every run starts from the same base checkpoint and uses the same data, steps, optimizer,
  schedule and precision. Runs with the same seed see the same batches in the same order, so comparisons at
  a seed are paired. Runs differ only in the arm, its weight, the learning rate and the seed.
- **Hardware:** one GPU per run (H200 for the stage I-III runs, H100 for later ones). Plain SFT takes about
  5.5 s/step, anchored arms 7-8 s/step, pretraining-text arms 8-10 s/step; a 2-epoch run takes 20-36 hours.

### Arms

Total loss is L_CE + λ · L_anchor. The teacher is a frozen copy of the base model.

| Arm | Anchor term | Computed on |
|---|---|---|
| `sft` | none | - |
| `cka` | 1 − linear CKA between student and teacher hidden states, per sequence, averaged over all 16 layers | SFT batch |
| `cka_mid` | the same, middle third of the layers (6-10) only | SFT batch |
| `mse` | MSE between student and teacher hidden states, normalised by the teacher's RMS, all layers | SFT batch |
| `cka_dynamic` | `cka`, with λ reset every step so that λ · L_CKA = r · L_CE (bias-corrected EMAs, β 0.99) | SFT batch |
| `cka_pt` | `cka`'s term | a second stream of pretraining-style text: 128 C4 documents (≤ 1,024 tokens) per step |
| `replay` | next-token cross-entropy | the same C4 stream |
| `kl_pt` | KL from the teacher's next-token distribution (temperature 1) | the same C4 stream |

**Weight calibration.** Each arm's weight is λ = c × λ_ref, so c is on a common scale across arms. λ_ref is
the median ratio of gradient norms ‖∇L_CE‖ / ‖∇L_anchor‖ over 16 training batches, measured on a pilot SFT
student (761 steps): CKA 5.49, CKA-mid 3.09, MSE 1.79, `cka_pt` 7.83, `replay` 0.565, `kl_pt` 0.895. For
`cka_dynamic`, c is the target ratio r itself.

### Evaluation

- **Learning** (what SFT is meant to teach) = mean(IFEval, GSM8K).
- **Retention** (tuning set) = mean(MMLU, ARC-Challenge, HellaSwag, Natural Questions).
- **Held-out retention** (not used for any choice) = mean(TriviaQA, AGIEval-English, MMLU-Pro).
- OLMES at a pinned commit, every test instance (no subsampling), always on H100. The base model scored on
  both clusters gives identical results on all ten tasks.
- Models are scored at 25%, 50%, 75% and 100% of training (steps 3,358, 6,717, 10,076, 13,434).
- Also logged along training: cross-entropy on the held-out SFT conversations and on held-out C4 text, and
  drift (mean linear CKA to the base model across layers).
- Base model: learning 27.1, retention 46.7, held-out retention 35.4.

### Protocol (pre-registered stages)

| Stage | Purpose | Runs |
|---|---|---|
| I. Noise floor | run-to-run variability | SFT and CKA (c 0.3) at lr 3e-5, seeds 0-2 |
| II. Learning rate | sensitivity | SFT and CKA at lr 1.5e-5, 3e-5, 6e-5 |
| III. Curves | learning-retention frontier per arm | SFT at 7 learning rates (5e-6 to 6e-5); CKA, CKA-mid, MSE at c ∈ {0.03, 0.1, 0.3, 1, 3} (lr 3e-5) and at lr 1.5e-5, 6e-5 (c 0.3); seed 0 |
| IV. Final comparison | each arm's selected setting at matched learning | seeds 0-2, paired |

- **Matched learning.** Arms are compared at L*, the highest learning score every arm reaches (50.4). A run
  is on its arm's frontier when no other run of that arm has both more learning and more retention; retention
  at L* is read off the frontier by linear interpolation.
- **Stage IV rule.** Per arm, the stage III run with the highest tuning retention among those with learning
  ≥ L* − 0.5. Primary outcome: held-out retention against SFT.
- **Added after the pre-registration:** `cka_pt` (same grid as the other arms, plus seeds 1-2 at c 3),
  the `replay` / `kl_pt` controls, `cka_dynamic` (r ∈ {0.003, 0.01, 0.03}), and the repetition experiment.
  These are exploratory and are not part of L* or the stage IV choice.
- **Uncertainty.** Seed sd from stage I; 95% t intervals over paired seeds; 95% paired bootstrap intervals
  over test instances for single-pair comparisons.

### Noise floor (stage I: three seeds, final models)

| Arm | Learning | Retention |
|---|---|---|
| SFT, lr 3e-5 | 50.7 ± 0.5 | 45.2 ± 0.0 |
| CKA, lr 3e-5, c 0.3 | 48.0 ± 0.1 | 45.2 ± 0.2 |

Seed sd is at most 0.5 on learning and 0.2 on retention, so a difference between two single runs below about
0.7 (learning) or 0.3 (retention) is noise.

## 1. CKA against SFT: no gain at matched learning

Every arm traces a learning-retention curve (SFT by learning rate, the anchored arms by weight). Arms are
compared at the highest learning level all of them reach, L* = 50.4.

| At L* = 50.4 | SFT | CKA | CKA-mid | MSE |
|---|---|---|---|---|
| Retention | 45.5 | 45.2 | 45.0 | 45.2 |
| Held-out retention | 34.0 | 33.6 | 33.5 | 33.5 |
| Difference from SFT (retention / held-out) | - | −0.3 / −0.4 | −0.5 / −0.5 | −0.3 / −0.5 |

The curve runs behind this (seed 0, final models):

| Arm | lr | c | Learning | Retention | Held-out |
|---|---|---|---|---|---|
| sft | 5e-6 | - | 47.9 | 45.9 | 35.0 |
| sft | 1e-5 | - | 48.6 | 45.8 | 34.8 |
| sft | 1.5e-5 | - | 48.5 | 45.8 | 34.3 |
| sft | 2e-5 | - | 50.4 | 45.5 | 34.0 |
| sft | 3e-5 | - | 50.6 | 45.2 | 33.4 |
| sft | 4e-5 | - | 48.7 | 44.2 | 32.7 |
| sft | 6e-5 | - | 49.6 | 42.2 | 31.3 |
| cka | 3e-5 | 0.03 | 50.5 | 45.2 | 33.5 |
| cka | 3e-5 | 0.1 | 50.1 | 45.1 | 33.5 |
| cka | 3e-5 | 0.3 | 48.0 | 45.3 | 33.9 |
| cka | 3e-5 | 1 | 47.2 | 45.1 | 34.1 |
| cka | 3e-5 | 3 | 42.7 | 45.3 | 34.4 |
| cka | 1.5e-5 | 0.3 | 48.3 | 45.8 | 34.6 |
| cka | 6e-5 | 0.3 | 48.7 | 43.5 | 31.8 |
| cka_mid | 3e-5 | 0.03 | 50.3 | 45.1 | 33.6 |
| cka_mid | 3e-5 | 0.1 | 50.4 | 45.0 | 33.5 |
| cka_mid | 3e-5 | 0.3 | 48.3 | 44.9 | 33.4 |
| cka_mid | 3e-5 | 1 | 46.7 | 45.2 | 33.6 |
| cka_mid | 3e-5 | 3 | 45.4 | 45.5 | 33.9 |
| cka_mid | 1.5e-5 | 0.3 | 47.6 | 45.7 | 34.4 |
| cka_mid | 6e-5 | 0.3 | 47.9 | 43.3 | 31.6 |
| mse | 3e-5 | 0.03 | 50.8 | 45.2 | 33.4 |
| mse | 3e-5 | 0.1 | 49.5 | 45.2 | 33.5 |
| mse | 3e-5 | 0.3 | 46.0 | 45.1 | 34.1 |
| mse | 3e-5 | 1 | 45.7 | 45.8 | 34.6 |
| mse | 3e-5 | 3 | 40.1 | 45.8 | 34.5 |
| mse | 1.5e-5 | 0.3 | 45.8 | 45.7 | 34.8 |
| mse | 6e-5 | 0.3 | 46.5 | 44.2 | 32.3 |

Reading: a stronger anchor costs learning (mostly IFEval) without buying retention; lowering SFT's learning
rate buys the same retention more cheaply.

Figures: `results/experiments/main/plots/learning_retention.png`, `curves.png`, `lambda_sensitivity.png`,
`lr_sensitivity.png`, `drift_layers.png`.

### Stage IV: the pre-registered three-seed comparison (complete)

Each arm at the setting the pre-registered rule selects (SFT lr 2e-5; CKA, CKA-mid, MSE at lr 3e-5, c 0.03),
seeds 0-2, paired by seed. All 12 runs trained and scored.

| Final models (mean ± sd over 3 seeds) | SFT | CKA | CKA-mid | MSE |
|---|---|---|---|---|
| **Learning** | 50.7 ± 0.3 | 50.3 ± 0.2 | 50.2 ± 0.5 | 50.6 ± 0.2 |
| GSM8K | 52.4 ± 1.2 | 52.1 ± 1.0 | 51.6 ± 0.4 | 53.0 ± 0.7 |
| IFEval | 48.9 ± 0.9 | 48.5 ± 1.3 | 48.7 ± 1.1 | 48.2 ± 0.7 |
| **Retention** | 45.5 ± 0.0 | 45.1 ± 0.0 | 45.0 ± 0.2 | 45.0 ± 0.2 |
| MMLU | 43.9 ± 0.1 | 43.9 ± 0.0 | 43.9 ± 0.2 | 44.0 ± 0.3 |
| ARC-C | 51.1 ± 0.1 | 51.0 ± 0.2 | 50.5 ± 0.4 | 50.2 ± 0.4 |
| HellaSwag | 68.6 ± 0.1 | 68.1 ± 0.2 | 68.1 ± 0.1 | 68.0 ± 0.3 |
| NQ | 18.4 ± 0.2 | 17.5 ± 0.2 | 17.3 ± 0.2 | 18.0 ± 0.4 |
| **Held-out retention** | 34.2 ± 0.2 | 33.7 ± 0.3 | 33.7 ± 0.2 | 33.7 ± 0.3 |
| TriviaQA | 50.3 ± 0.2 | 48.5 ± 0.3 | 48.5 ± 0.1 | 48.9 ± 0.2 |
| AGIEval-En | 36.2 ± 0.5 | 36.3 ± 0.7 | 36.4 ± 0.5 | 36.0 ± 0.9 |
| MMLU-Pro | 16.2 ± 0.1 | 16.3 ± 0.2 | 16.2 ± 0.2 | 16.3 ± 0.1 |

Anchored arm − SFT at the same seed: mean (seeds 0, 1, 2) [95% t interval over the seed pairs].

| | Retention | Held-out retention | Learning |
|---|---|---|---|
| CKA − SFT | −0.4 (−0.4, −0.4, −0.4) [−0.4, −0.3] | −0.6 (−0.4, −0.8, −0.4) [−1.1, −0.0] | −0.4 (+0.1, −0.5, −0.7) [−1.5, +0.7] |
| CKA-mid − SFT | −0.5 (−0.5, −0.4, −0.8) [−1.1, +0.0] | −0.5 (−0.4, −0.7, −0.5) [−1.0, −0.0] | −0.5 (−0.0, −0.2, −1.2) [−2.0, +1.0] |
| MSE − SFT | −0.5 (−0.3, −0.4, −0.6) [−0.9, −0.0] | −0.5 (−0.6, −0.6, −0.4) [−0.8, −0.3] | −0.0 (+0.4, −0.3, −0.3) [−1.1, +1.0] |

Reading: learning is matched (every interval includes zero). Every anchored arm retains less than SFT in
every seed, by 0.3-0.8 points, on both the tuning and the held-out tasks; the intervals exclude zero for CKA
and MSE on both measures. The loss is concentrated in fact recall (NQ −0.4 to −1.1, TriviaQA −1.4 to −1.8)
and HellaSwag (−0.5). Anchoring to the base model's representations on the SFT batch does not reduce
forgetting; it slightly increases it.

## 2. Dynamic CKA weighting does not help

`cka_dynamic` sets the weight so the anchor term is a fixed ratio of the cross-entropy (EMA of both, β 0.99).

| Final models, seed 0 | SFT | fixed c 0.03 | fixed c 0.1 | fixed c 0.3 | fixed c 1 | fixed c 3 | dyn 0.003 | dyn 0.01 | dyn 0.03 |
|---|---|---|---|---|---|---|---|---|---|
| **Learning** | 50.6 | 50.5 | 50.1 | 48.0 | 47.2 | 42.7 | 50.4 | 49.2 | 44.6 |
| GSM8K | 51.8 | 51.6 | 51.8 | 51.5 | 51.3 | 48.8 | 52.0 | 51.8 | 50.3 |
| IFEval | 49.4 | 49.4 | 48.4 | 44.5 | 43.1 | 36.6 | 48.8 | 46.6 | 39.0 |
| **Retention** | 45.2 | 45.2 | 45.1 | 45.3 | 45.1 | 45.3 | 45.1 | 45.3 | 45.0 |
| MMLU | 43.9 | 43.9 | 43.5 | 43.9 | 43.7 | 44.2 | 43.6 | 43.9 | 43.8 |
| ARC-C | 50.8 | 50.8 | 50.3 | 50.6 | 49.4 | 50.3 | 50.7 | 50.3 | 49.4 |
| HellaSwag | 68.3 | 68.2 | 68.3 | 68.4 | 68.5 | 68.0 | 68.4 | 68.4 | 68.5 |
| NQ | 17.7 | 17.7 | 18.2 | 18.2 | 18.6 | 18.9 | 17.9 | 18.4 | 18.4 |
| **Held-out retention** | 33.4 | 33.5 | 33.5 | 33.9 | 34.1 | 34.4 | 33.3 | 33.8 | 34.2 |

Retention is flat (45.0-45.3) across every weight, fixed or dynamic. Each dynamic run lands on the
fixed-weight curve: its anchor-to-loss ratio after warm-up equals that of a fixed weight (0.003 ↔ c 0.03,
0.01 ↔ c 0.1-0.3, 0.03 ↔ c 1), and so do its scores.

Figure: `results/experiments/main/plots/addendum.png`.

## 3. Drop then recovery, and its cause

### The phenomenon (plain SFT, lr 3e-5, three seeds; change from the base model)

| | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| HellaSwag | −3.67 | −3.69 | −0.95 | −0.90 |
| ARC-C | −2.76 | −3.53 | −0.65 | −0.26 |
| MMLU | −1.26 | −1.62 | −0.54 | −0.24 |
| NQ | −4.47 | −4.59 | −4.71 | −4.48 |
| TriviaQA | −5.21 | −6.30 | −6.31 | −6.43 |
| GSM8K | +14.56 | +17.29 | +20.85 | +22.31 |
| IFEval | +19.29 | +21.38 | +25.39 | +24.89 |

Multiple-choice and completion scores sink during epoch 1 and recover between 50% and 75%, exactly where two
things change at once: the data start repeating and the learning rate has decayed to half its peak. Fact
recall (NQ, TriviaQA) never recovers.

### The repetition experiment

Two runs with the same learning rate at every step (6,717 steps, lr 3e-5, seed 0), differing only in the data:
one sees the full mixture once (new data throughout); the other sees a random half twice (repeats from step
3,358). Pre-specified readings: only the repeating arm rebounds = repetition; both = the schedule; neither =
something else.

| HellaSwag (base 69.0) | New data | Repeating | Repeating − new |
|---|---|---|---|
| Step 420 | 67.7 | 67.1 | −0.5 [−0.9, −0.1] |
| Step 2,099 | 66.0 | 66.1 | +0.1 [−0.3, +0.5] |
| Step 3,358 (midpoint) | 66.0 | 66.3 | +0.2 [−0.2, +0.7] |
| Step 3,778 | 65.8 | 68.9 | +3.0 [+2.6, +3.5] |
| Step 5,037 | 65.9 | 68.5 | +2.6 [+2.2, +3.1] |
| Step 6,717 (final) | 66.1 | 68.6 | +2.5 [+2.0, +2.9] |

Change from the midpoint to the end (95% paired bootstrap intervals over test instances):

| | New data | Repeating | Repeating − new |
|---|---|---|---|
| HellaSwag | +0.1 [−0.3, +0.4] | +2.3 [+1.9, +2.7] | +2.2 [+1.7, +2.8] |
| ARC-C | +1.3 [−0.4, +2.9] | +0.9 [−0.7, +2.6] | −0.3 [−2.8, +2.1] |
| MMLU | +1.0 [+0.3, +1.6] | +0.3 [−0.3, +1.0] | −0.6 [−1.6, +0.3] |
| NQ | +0.4 [−0.3, +1.1] | +0.3 [−0.4, +1.0] | −0.0 [−1.0, +0.9] |
| TriviaQA | +0.1 [−0.5, +0.6] | −0.8 [−1.3, −0.2] | −0.8 [−1.6, −0.1] |
| GSM8K | +5.4 [+3.0, +7.8] | +5.8 [+3.4, +8.3] | +0.4 [−3.0, +3.8] |
| IFEval | +4.3 [+0.4, +7.8] | +3.9 [+0.2, +7.6] | −0.4 [−5.5, +5.2] |

Reading: **only the repeating arm rebounds, so the recovery is caused by repetition.**

- The arms match at the midpoint; the rebound is complete within 420 steps of the second pass.
- The new-data arm stays flat even as its learning rate decays to zero, which rules out the schedule.
- It is not a scoring artefact: rescored against each ending's unconditional likelihood, the repeating arm
  returns to 54.6-55.8 (base 55.2) while the new-data arm stays at 52.9-53.2.
- The late learning gains (GSM8K, IFEval) are the same in both arms, so they are not a repetition effect.
- Caveats: one seed; the effect is clear on HellaSwag only (ARC-C and MMLU intervals include zero); TriviaQA
  ends 0.8 lower with repetition.

Figure: `results/experiments/dip/plots/dip.png`.

## 4. Future work: anchoring on pretraining text (`cka_pt`)

Motivation: result 3 suggests that what the model sees again matters more than how its representations are
constrained on the SFT batch. `cka_pt` applies the CKA anchor on pretraining text instead. (These runs were
launched before the repetition experiment finished; the link is a motivation in hindsight.)

### Against plain SFT

Final models, seed 0, both at lr 3e-5 (`cka_pt` at c 3):

| | SFT | cka_pt | Difference |
|---|---|---|---|
| **Learning** | 50.6 | 52.0 | +1.4 |
| GSM8K | 51.8 | 52.9 | +1.1 |
| IFEval | 49.4 | 51.0 | +1.7 |
| **Retention** | 45.2 | 45.5 | +0.4 |
| MMLU | 43.9 | 44.6 | +0.7 |
| ARC-C | 50.8 | 50.9 | +0.2 |
| HellaSwag | 68.3 | 67.8 | −0.5 |
| NQ | 17.7 | 18.7 | +1.1 |
| **Held-out retention** | 33.4 | 34.3 | +0.9 |
| TriviaQA | 48.2 | 51.0 | +2.8 |

It is the only run above SFT's learning-retention frontier: SFT needs lr 2e-5 to reach retention 45.5, and
then learns 50.4 against `cka_pt`'s 52.0.

At 50% of training, three seeds paired with SFT (95% t interval over seed pairs):

| | SFT | cka_pt | Difference | By seed | 95% interval |
|---|---|---|---|---|---|
| Learning | 46.4 ± 0.1 | 47.9 ± 0.4 | +1.5 | +1.9, +1.5, +1.1 | [+0.5, +2.5] |
| Retention | 43.3 ± 0.3 | 44.8 ± 0.5 | +1.5 | +1.7, +1.6, +1.1 | [+0.7, +2.3] |
| HellaSwag | 65.3 ± 0.2 | 67.8 ± 0.1 | +2.5 | +2.8, +2.5, +2.3 | [+1.9, +3.2] |
| TriviaQA | 48.3 ± 0.3 | 51.0 ± 0.1 | +2.6 | +2.4, +3.0, +2.5 | [+1.8, +3.5] |

### Against controls on the same text (mid-training only)

| | SFT | cka_pt | replay | kl_pt |
|---|---|---|---|---|
| Seed 1, 50%: learning | 46.5 | 48.0 | 46.2 | 47.5 |
| Seed 1, 50%: retention | 42.9 | 44.6 | 44.3 | 45.3 |
| Seed 1, 25%: learning | 44.0 | 45.1 | 45.3 | 45.5 |
| Seed 1, 25%: retention | 43.5 | 44.9 | 44.2 | 45.0 |
| Seed 0, 25%: learning | 43.3 | 43.3 | 43.8 | 45.3 |
| Seed 0, 25%: retention | 43.1 | 44.9 | 44.7 | 45.7 |

`cka_pt` − replay at seed 1, 50%: learning +1.9 [−0.1, +3.9], retention +0.2 [−0.3, +0.7] (paired bootstrap
over instances).

### What is and is not established

- Established: `cka_pt` beats plain SFT (final model at one seed; mid-training at three seeds).
- Initial evidence: at 50% of training, in the one seed compared, `cka_pt` learns more than replay on the same
  text at equal retention.
- Open, and the proposed future work:
  - Final models at more seeds. Seeds 1 and 2 of `cka_pt` were stopped at about 55% of training.
  - `replay` and `kl_pt` trained to completion. Without them it is unresolved whether the gain comes from the
    CKA anchor or simply from seeing pretraining text; `kl_pt` retains as much as or more than `cka_pt` at 25% and at 50%
    (seed 1, 50%: `cka_pt` − `kl_pt` learning +0.6 [−1.3, +2.3], retention −0.7 [−1.1, −0.3]).
  - Whether the mid-training advantage survives to the end: plain SFT recovers most of its drop in epoch 2,
    so mid-training gaps overstate final ones.

## Paper figures

`python scripts/paper_figures.py` writes these to `results/figures/` as vector PDF (for LaTeX) and PNG.

| File | Shows | Supports |
|---|---|---|
| `fig_frontier` | learning against retention and held-out retention for every arm (seed 0, final models) | sections 1, 2, 4 |
| `fig_weight` | learning and retention against anchor weight, plain SFT as reference | sections 1, 2 |
| `fig_dip` | plain SFT's scores along training (3 seeds); the repetition experiment | section 3 |
| `fig_cka_pt` | `cka_pt` − SFT per task: three paired seeds at 50%, and the seed-0 final model | section 4 |

## Fitting four pages

Suggested main-text items; everything else can go to an appendix or be cited from the repository.

- **Table 1:** retention and held-out retention at matched learning (section 1), with the stage IV
  three-seed row once complete.
- **Figure 1:** `learning_retention.png` (all arms' curves, `cka_pt` c 3 marked).
- **Figure 2:** `dip.png` (drop then recovery, and the repetition experiment).
- **Table 2:** `cka_dynamic` against fixed weights, learning and retention rows only (section 2).
- **Table 3 (future work):** `cka_pt` against SFT, final model and three-seed mid-training rows (section 4).
- Appendix: the full curve table, per-task rows, the noise floor, the controls on C4 text.

## Reproducing the tables

```bash
python scripts/report.py configs/experiments/cka_main.yaml   # main report (on the cluster holding all runs)
python scripts/addendum_report.py                            # cka_pt seeds, controls, cka_dynamic, stage IV
python scripts/dip_report.py                                 # drop-then-recovery and the repetition experiment
```
