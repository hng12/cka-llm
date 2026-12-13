# CKA post-training experiment: procedure

> **Note (2026-12-12).** This is the dated record of the procedure and is kept as written; only
> the paths of files that have since moved are updated. Some files it mentions were removed when
> the repository was tidied: the pilot sweep (its spec, runs and reports) and the packing
> profiles (`results/packing.json`, `results/packing_mps.json`). They are in the history at
> commit `a8b1c359`, e.g. `git show a8b1c359:results/packing.json`.

Written 2026-11-17 alongside `configs/experiments/cka_main.yaml` (stages, selections and
pre-registered rules), before any result of the main runs existed. Results go to
`results/experiments/main/report.md` (`python scripts/report.py configs/experiments/cka_main.yaml`).

## 1. Audit of the existing arms

All arms train OLMo-2-0425-1B (`configs/models/olmo2_1b_base.yaml`, revision f83cd64,
stage-2 ingredient 3) on the same data with the same loop (`src/ckallm/training/trainer.py`).
The objective is `L = L_CE + λ · L_reg`:

| arm | config | `L_reg` | teacher |
|---|---|---|---|
| SFT | `sft.yaml` | none | none (a frozen base copy only for drift diagnostics) |
| CKA | `cka.yaml` | mean over the 16 block outputs ℓ (hidden states 1..16, the last after the final norm) of `1 − CKA_ℓ` | frozen copy of the base |
| CKA-mid | `cka_mid.yaml` | the same over blocks 6–10 (the middle third, `resolve_layers("mid", 16)`) | frozen copy of the base |
| MSE | `mse.yaml` | mean over the 16 layers of the per-token squared error divided by the teacher's mean squared activation | frozen copy of the base |
| CKA-EMA (deferred) | `cka_ema.yaml` | as CKA | EMA of the student (decay 0.999), starting at the base |

* CE: next-token cross-entropy on assistant tokens (open-instruct masking), averaged over
  every labelled token of the 128-sequence step.
* CKA: linear CKA between student and teacher hidden states over the non-padding tokens of
  each sequence (centred per sequence, Gram or feature form), averaged over sequences in the
  step and over the selected layers. Padding is excluded by masking before centring.
* All anchors compare the same tokens (`positions: all`, every non-padding token) and are
  averaged (not summed) over layers, so their scale does not grow with the number of layers.
* Teachers are run without gradients; the frozen teacher now uses the student's weight dtype
  (float32) under the same bf16 autocast, so at step 0 student and teacher compute
  identically and every anchor and its gradient start at zero (measured: §4).

## 2. The training recipe, verified

Against open-instruct `docs/olmo2.md` (the OLMo-2-0425-1B SFT command), the defaults of
`open_instruct/finetune.py` at b09c1f2 (2025-04-08, the version used on 2025-04-18) and
accelerate 1.6 (which resolves DeepSpeed's `"gradient_clipping": "auto"` to 1.0):

| setting | official | ours | |
|---|---|---|---|
| learning rate | 3e-5 | 3e-5 (was 2e-5 in the pilot) | ✓ |
| schedule | linear, warmup ratio 0.03 | same (403 warmup steps) | ✓ |
| epochs | 2 | 2 = 13,434 steps (was 1 in the pilot) | ✓ |
| effective batch | 2/GPU × 8 GPUs × 8 accumulation = 128 | 16 × 8 accumulation = 128 (one GPU) | ✓ |
| max sequence length | 4096 (truncate) | 4096 (truncate) | ✓ |
| optimizer | AdamW, β (0.9, 0.999), ε 1e-8, weight decay 0 | same | ✓ |
| gradient clipping | 1.0 | 1.0 | ✓ |
| precision | bf16 (DeepSpeed ZeRO-3) | bf16 autocast, fp32 master weights | ≈ |
| data | tulu-3-sft-olmo-2-mixture-0225, all 866,138 | same, minus 2,000 held out; 4,326 with no assistant token after truncation dropped (as open-instruct) → 859,812 | ≈ |
| template / BOS | tulu, `--add_bos` | the verbatim template, which adds BOS | ✓ |
| loss averaging | "mean" per 2-sequence micro-batch, then over micro-batches | exact token mean over the 128-sequence step | deliberate |

## 3. Infrastructure added (2026-11-16/17)

* **Experiment manifest + launcher** (`ckallm/experiments.py`, `scripts/experiment.py`):
  stages expand into runs named by configuration only (shared runs train once); every
  submission is checked to differ only in arm, weight, learning rate and seed.
* **Packing:** several runs per GPU job (`scripts/train_pack.py`, `slurm/train_pack.sbatch`,
  per-process GPU-memory cap), and three OLMES suites at a time per evaluation job
  (`run_olmes.py --parallel`).
* **Seeds and reproducibility** (`ckallm/training/repro.py`): seeds for Python, NumPy,
  PyTorch, CUDA and data order recorded per job with the git commit + uncommitted diff,
  library versions, GPU/driver, model/tokenizer revision, chat-template hash, dataset
  revision and processed-data fingerprint; optional deterministic kernels.
* **Checkpointing:** resumable state every 1,000 steps (weights, optimizer, scheduler, RNG,
  data position, weighting, EMA teacher); clean stop 15 min before the 24 h limit (exit 75)
  and automatic resubmission; HF snapshots every 0.5 epoch + final; `HOLD` file pauses all runs.
* **Evaluation:** every snapshot and final model submit their own OLMES job; trainer
  evaluations at step 0 and every 1,000 steps of the held-out SFT conversations and of
  1,981 C4 documents (also logged on fixed halves, no longer used); per-layer drift; per-loss gradient norms every
  200 steps; stop on non-finite loss/gradient.
* **Calibration** (`scripts/calibrate_lambda.py`), **analysis** (`ckallm/analysis.py`:
  per-instance scores, dev/test halves, paired bootstrap, seed statistics) and **report**
  (`scripts/report.py`: stage tables and the plan's plots).

## 4. Bugs found and fixed before the main runs

| bug | effect | fix |
|---|---|---|
| CKA computed under bf16 autocast | Gram products rounded to bf16: error up to 7.8e-4 in 1 − CKA (up to 11× its value at ~1e-3); −1e-4 instead of 0 at student = teacher; noisy anchor gradients (affects every pilot CKA run) | CKA always in float32 (error now ≤ 9e-7 with TF32) |
| additive ε in CKA's denominator | 1 − CKA(x, x) ≈ 3e-5 instead of 0; a spurious gradient towards anisotropic Grams | guard only against 0/0 |
| exported `tokenizer_class: TokenizersBackend` (transformers 5) | every pilot evaluation job failed at load | write the source model's class + chat template (as Ai2's SFT release) |
| exported `rope_parameters` without `rope_theta` (transformers 5) | OLMES (transformers 4.57) silently used RoPE base 10,000 instead of 500,000: base model MMLU 44.4 → 32.6 | write the 4.x keys too; logits now identical to the original checkpoint, and the exported base scores TriviaQA 54.6 / NQ 22.0 as the original does (54.6 / 21.9) |
| `--set optim.lr=3e-05` | YAML 1.1 reads `3e-05` as a string | overrides serialised as YAML (`3.0e-05`) |
| held-out split of the full mixture | first 2,000 rows of the raw file are all oasst1 | seeded shuffle first (same held-out set as the pilot) |
| evaluation consumed the training RNG | trajectory depended on the evaluation schedule (only with token subsampling) | evaluation on its own fixed random stream |

## 5. Checks (all passing)

* `pytest`: 86 tests, including `tests/test_sanity.py`, the plan's ten sanity checks on a tiny
  OLMo 2: λ = 0 reproduces SFT bit for bit; frozen teachers never change or receive
  gradients; the EMA teacher starts at the base and moves only by EMA; anchors and their
  gradients are zero at identical init; CKA-mid anchors blocks 6–10; all methods see the
  same tokens and batches; padding is excluded; CKA is stable (outliers, bf16 inputs,
  flat spectra, autocast); loss scale is independent of the number of layers;
  time-limit stop + resume restores optimizer, scheduler, RNG, weighting and EMA state.
* GPU smoke tests of every arm on the real model (`results/checks/smoke.json`): train,
  evaluate (dev/test, C4), snapshot, export; anchors exactly 0 at step 1; SIGUSR1 →
  checkpoint → exit 75 → resume; snapshots submit their OLMES jobs from the compute node.
* GPU numerics (`results/checks/determinism.json`): λ = 0 vs SFT identical losses; anchors at
  step 0: value 0, gradient norm ≤ 8e-8 (CE: 1.4); CKA error ≤ 9e-7 (TF32); deterministic
  kernels (warn-only) cost 11% and leave one nondeterministic op (memory-efficient attention
  backward); strict mode (`warn_only: false`) makes runs bit-for-bit reproducible at +60% time
  per step (2.48 vs 1.56 s, smoke setting). With strict kernels, repeated runs and runs stopped
  by SIGUSR1 and resumed match an uninterrupted run exactly (losses, gradient norms and final
  weights: max difference 0.0, CKA and CKA-EMA, gradient diagnostics on;
  `results/checks/resume_check.json`). The main runs use the default kernels: their run-to-run
  noise is part of the seed variance.

## 6. Calibration of λ

`λ = c × λ_ref`, `λ_ref = median_steps ||∇L_CE|| / ||∇L_reg||` on every transformer block
(1.07B parameters; the same subset for every arm), over 16 optimizer steps (2,048
conversations from the training data, steps 1,000–1,015 of the seed-0 order), at the pilot
SFT student (761 SFT steps; drift 1 − CKA ≈ 0.02), with the frozen base as teacher. At the
base itself every anchor's gradient is zero (`results/calibration/grad_ratio_base.json`), so
calibration needs an adapted student. Ai2's fully trained SFT model is measured too
(`grad_ratio_ai2-sft.json`) to show how the ratio moves over training.

Measured 2026-11-17 (`results/calibration/grad_ratio_lam-sft-s0.json`; CE gradient norm
0.71–0.92; anchor and CE gradients nearly orthogonal, cosine −0.01 to +0.00):

| arm | λ_ref (median) | IQR | range | anchor value | weights at c = 0.03 / 0.1 / 0.3 / 1 / 3 |
|---|---|---|---|---|---|
| CKA | 5.49 | 4.98–5.83 | 4.69–6.67 | 1 − CKA 0.0185 | 0.165 / 0.549 / 1.65 / 5.49 / 16.5 |
| CKA-mid | 3.09 | 2.44–3.45 | 2.10–3.88 | 1 − CKA 0.0203 | 0.0927 / 0.309 / 0.927 / 3.09 / 9.27 |
| MSE | 1.79 | 1.64–1.90 | 1.12–2.18 | rel. MSE 0.0834 | 0.0537 / 0.179 / 0.537 / 1.79 / 5.37 |

At Ai2's fully trained SFT model (`grad_ratio_ai2-sft.json`, 8 steps; drift 1 − CKA ≈ 0.045)
the ratios are CKA 4.30, CKA-mid 2.40, MSE 1.28: 22–29% lower than at the pilot student and
in the same order, so the common scale holds over training (the grid spacing is 3.3×). By then
the anchors oppose further learning (cosine with the CE gradient: CKA −0.19, CKA-mid −0.05,
MSE −0.24).

Grid: c ∈ {0.03, 0.1, 0.3, 1, 3} for every anchored arm (c = 0 is SFT). The provisional
c = 0.3 for stages I–II (the grid median) was fixed before the calibration result.

## 7. Runs and compute

| stage | runs | H200-hours (one run per GPU) |
|---|---|---|
| I noise floor | CKA s0–2, SFT s0–2 (lr 3e-5, c 0.3) | 156 |
| II learning rate | CKA, SFT at 1.5e-5 and 6e-5, s0 | 104 |
| III λ (superseded 2026-11-22 by the curves, §10) | CKA (4 new), CKA-mid (5), MSE (5), s0 | 393 |
| IV final | 2 new seeds per anchored arm (+2 for CKA if c ≠ 0.3) | 109–169 |
| total | ~31–33 runs | ~760–820 |

Measured seconds per step on one H200 (pilot): SFT 5.9, MSE 7.3, CKA-mid 7.35, CKA 8.0.
Packing (2026-11-17, real configs, 30 steps; `results/packing.json`, `results/packing_mps.json`):
one CKA run alone 8.7 s/step (8.75k tokens/s, 62.7 GB); two sharing an H200 14.7 s/step each,
**1.21×** the throughput (1.27× under NVIDIA MPS: not worth a daemon per job); one SFT run alone
4.95 s/step, two sharing 10.5 s/step each, **0.96×**. Anchored arms therefore share GPUs in
pairs, SFT runs get their own (stages I–II were launched before this was measured, every arm
paired; under the 6-running-jobs-per-user limit on gpu_h200 that costs little: ~240 vs ~255
GPU-hours, ~55 vs ~52 h wall-clock). A CKA run peaks at 62.7–64.3 GB of its 66.7 GB share; a run
that still runs out of memory resumes from its checkpoint (twice at most). Evaluation:
4 exports per run × ~1 H100-hour (7 suites, 3 at a time) ≈ 130 H100-hours, plus the full
base and post-trained suites on the stage IV final models (~60 H100-hours).

**Update 2026-11-18: packing dropped.** In production the 30-step profile did not hold: a CKA
pair ran at 15.9–17 s/step per run against 7.5–8.5 s/step for a CKA run alone (no gain), and
every paired CKA run ran out of its 66.4 GiB share at step ~6,721, just after the epoch
boundary. An epoch has 53,738 micro-batches, not a multiple of 8, so in epoch 2 each step
takes the last 2 micro-batches of one length-sorted window and the first 6 of the next: the
step's longest micro-batch is no longer processed first (before the gradient buffers exist),
and the peak rises from 62.1 to 65.9 GiB. The four stopped runs lost ~16 h each (three
out-of-memory retries from step 6,000) and were resumed on one GPU each (step 6,001 reproduced
the earlier attempt's losses exactly); the manifest now gives every run its own GPU.
The epoch-2 step composition (the shortest 32 conversations of one 128-conversation window with
the longest 96 of the next) is the same for every arm at a given seed, so comparisons stay
paired; it is kept unchanged because stage I runs are reused in stage IV.

## 8. Evaluation and selection (pre-registered in the manifest)

Revised 2026-11-17, before any result was used for a choice: per-instance dev/test halves
were replaced by Ai2's practice of tuning on development benchmarks and reporting held-out
ones (OLMo 2, arXiv:2501.00656, §2.5 / Table 6; Tülu 3, arXiv:2411.15124, §2.2 / §7). Every
set is used whole.

| purpose | learning | retention |
|---|---|---|
| tuning (choose lr and λ) | IFEval, GSM8K (Tülu 3 development; 1,860 items); held-out SFT CE (2,000 conversations) | MMLU, ARC-C, HellaSwag, NQ (OLMo 2 development; 28,866 items); C4 CE (1,981 documents) |
| reporting only | Tülu 3 unseen suite (being verified) | TriviaQA, AGIEval, MMLU-Pro (OLMo 2 held-out, minus GSM8K; 22,671 items) |

Sampling error of one model's score: retention composite ≈ 0.4 points, learning composite
≈ 1.3 points (IFEval alone 2.1); held-out SFT / C4 CE differences between models ≈ 0.001 nats.
Seed-to-seed spread at 0.5 epoch is of the same order or larger, so more seeds, not more
evaluation items, are what sharpen the comparison.

Selection rules: see §10 (the curve comparison, since 2026-11-22). The original rules (a
shared learning rate kept at 3e-5 unless CKA improved by > 2 seed sd, then per arm the c
with the best retention within an acceptable learning loss of SFT) were retired before any
stage III run, for the reason given there.

Final: mean ± sd over 3 matched seeds, per-seed values, paired differences against SFT,
paired bootstrap intervals over instances; held-out retention is the primary reported
outcome; learning–retention curves over snapshots (every 0.5 epoch).

## 9. Reference point (base model, step 0)

The base model exported like every run (bf16, tulu chat template; `checkpoints/base-chat`),
every instance, dev / test halves: IFEval 23.4 / 25.5, GSM8K (chat, CoT) 30.6 / 28.8,
TriviaQA 54.4 / 54.9, Natural Questions 21.7 / 22.3 (MMLU, ARC-C, HellaSwag re-running after the
config fix). Held-out SFT CE 1.182 and C4 CE 2.750 nats (every run's step-0 evaluation).

## 10. Stages I–II results and the revised design (2026-11-22)

**Results** (final models, every instance; `report.md`). At lr 3e-5, CKA (c = 0.3) minus SFT,
paired by seed (3 seeds): learning −2.6 (IFEval −4.9, GSM8K −0.4), tuning retention +0.0,
held-out retention +0.1, TriviaQA +1.2, NQ +0.6, C4 CE −0.019 nats; drift (mean CKA to the
base) 0.992 vs 0.959. Seed sd: learning ≤ 0.5, retention ≤ 0.2 points. Lowering SFT's learning
rate to 1.5e-5 (seed 0) gave learning −2.0, retention +0.6, held-out retention +0.9, TriviaQA
+2.9, C4 CE −0.083: SFT at 1.5e-5 beats CKA at 3e-5 on every score. CKA's effect grows with
the learning rate (CKA − SFT retention: +0.0 at 1.5e-5, +0.1 at 3e-5, +1.3 at 6e-5).

**Why the design changed.** The learning rate is itself a learning–retention dial, so a
comparison at one shared learning rate mixes up the anchor's effect with "train more gently".
Decided with the user on 2026-11-22, before any stage III run: compare arms by their
learning–retention curves, and give every arm its own best settings.

**Revised stages III–IV** (manifest `stages`, `selection`):

* **III. Curves.** Every arm gets the same budget, 7 runs at seed 0. SFT turns its only dial,
  lr ∈ {0.5, 1, 1.5, 2, 3, 4, 6}·1e-5. Each anchored arm turns both: the original weight grid
  c ∈ {0.03, 0.1, 0.3, 1, 3} at lr 3e-5, and lr ∈ {1.5, 6}·1e-5 at c = 0.3. Six of the 28 are
  stage I–II runs; 22 are new (SFT 4, CKA 4, CKA-mid 7, MSE 7; ~590 H200-hours, one run per GPU).
* **Analysis.** An arm's frontier is its runs that no other run of the same arm beats on both
  learning and retention (tuning sets). Retention is read off each frontier by linear
  interpolation at matched learning levels; one arm beats another if its frontier retains
  more at the same learning. Single-run differences below ~0.5 point are noise.
* **Matched learning level** L\* = the highest learning score every arm reaches.
* **IV. Final.** Per arm, the run with the highest retention among its curve runs with
  learning ≥ L\* − 0.5, repeated with seeds 0–2. Primary outcome: held-out retention against
  SFT at matched learning, paired by seed, with the learning scores shown to confirm the match.
  This replaces the acceptable-learning-loss rule.
* **Compute.** Every run sees the same data for the same 13,434 steps; every arm gets the same
  number of tuning runs; GPU-hours per arm are reported (an anchored run costs ~1.3× an SFT run
  for the frozen teacher's forward pass).
* **Before launch.** CKA-mid and MSE had not trained in this experiment: a 30-step check of
  each on the real data and weights (`scripts/jobs/check_arms.sh`, `results/checks/arm_check.json`)
  gates their 14 runs. Snapshot weights are deleted by the keeper once evaluated (disk).

