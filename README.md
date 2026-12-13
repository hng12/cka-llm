# Gram Anchoring and CKA for LLM Post-Training

Final project for CPSC 4880 (Henry Ng, Ethan Hao).

Supervised fine-tuning (SFT) teaches a pretrained language model to follow instructions, and
costs it some of what it knew. We test whether anchoring the model's hidden representations to
its pretrained self reduces that loss. We fine-tune OLMo 2 1B on Ai2's SFT mixture with Ai2's
recipe and add a penalty that keeps the student's hidden states close to those of the frozen
base model: `1 − linear CKA`, or MSE as a simpler baseline. Linear CKA is the normalised inner
product of the two models' Gram matrices over the tokens of a sequence, so `1 − CKA` is a
normalised Gram-matching distance.

Every run is scored on what it learns and on what it retains:

- **Learning** = mean of IFEval and GSM8K (chat format).
- **Retention** = mean of MMLU, ARC-Challenge, HellaSwag and Natural Questions (the base
  model's few-shot format).
- **Held-out retention** = mean of TriviaQA, AGIEval-English and MMLU-Pro.

Settings are chosen on the learning and retention scores. Held-out retention is never used for
a choice.

## Findings

1. **A CKA anchor to the base model does not beat plain SFT.** At the highest learning score
   every arm reaches (50.4), each anchored arm retains 0.3 to 0.5 points less than SFT.
   Stronger anchors cost learning and buy little retention; lowering SFT's learning rate buys
   more retention for less learning.
2. **Balancing the CKA weight dynamically against the task loss does not help.** Retention
   stays at 45.0 to 45.3 for every CKA weight, fixed or dynamic, while learning falls as the
   anchor strengthens.
3. **Retention drops during the first epoch and recovers in the second, and the recovery comes
   from the data repeating.** With SFT at lr 3e-5, HellaSwag falls from 69.0 to 65.3 by the
   midpoint and returns to 68.1. In a controlled pair of runs with the same learning rate at
   every step, the run whose second half repeats data gains 2.3 HellaSwag points after the
   midpoint (95% interval 1.9 to 2.7) and the run that keeps seeing new data gains 0.1
   (−0.3 to 0.4). The effect is clear on HellaSwag only, and fact recall (Natural Questions,
   TriviaQA) does not recover.
4. **Future work: applying the CKA anchor on pretraining text instead (CKA-PT) gives positive
   initial results.** Its best run is the only one above SFT's learning-retention frontier.
   Its controls on the same text were not trained to completion, so it is not yet established
   that the gain comes from the anchor.

Final models at seed 0. SFT, CKA, CKA-mid and MSE are at the settings of the final comparison.
Dynamic CKA is at ratio 0.003, the ratio that CKA's fixed weight (*c* = 0.03) averages after
its first 1,000 steps, and CKA-PT is at its best setting:

| | Base model | SFT | CKA | CKA-mid | MSE | Dynamic CKA | CKA-PT |
|---|---|---|---|---|---|---|---|
| Learning rate | - | 2e-5 | 3e-5 | 3e-5 | 3e-5 | 3e-5 | 3e-5 |
| Relative weight *c* | - | - | 0.03 | 0.03 | 0.03 | 0.003 | 3 |
| Learning | 27.1 | 50.4 | 50.5 | 50.3 | 50.8 | 50.4 | 52.0 |
| Retention | 46.7 | 45.5 | 45.2 | 45.1 | 45.2 | 45.1 | 45.5 |
| Held-out retention | 35.4 | 34.0 | 33.5 | 33.6 | 33.4 | 33.3 | 34.3 |

Seed-to-seed standard deviation is at most 0.5 on learning and 0.2 on retention. The final
comparison repeats the first four arms with seeds 0 to 2. All numbers, with per-task rows and
intervals, are in [`docs/RESULTS.md`](docs/RESULTS.md).

## Arms

The loss is `L_CE + λ · L_anchor`, with a frozen copy of the base model as the teacher.

| Arm | Config | Anchor term | Computed on |
|---|---|---|---|
| SFT | `sft.yaml` | none | - |
| CKA | `cka.yaml` | `1 − linear CKA` between student and teacher hidden states, per sequence, averaged over all 16 layers | SFT batch |
| CKA-mid | `cka_mid.yaml` | the same on the middle third of the layers (6 to 10) | SFT batch |
| MSE | `mse.yaml` | squared error between hidden states, relative to the teacher's mean square, all layers | SFT batch |
| Dynamic CKA | `cka_dynamic.yaml` | CKA's term, with λ reset every step so that `λ · L_CKA = r · L_CE` | SFT batch |
| CKA-PT | `cka_pt.yaml` | CKA's term | 128 C4 documents per step |
| Replay (control) | `replay.yaml` | next-token cross-entropy | the same C4 documents |
| KL-PT (control) | `kl_pt.yaml` | KL from the teacher's next-token distribution | the same C4 documents |

Each arm's weight is `λ = c × λ_ref`, where `λ_ref` is the ratio of the cross-entropy gradient
norm to the anchor's gradient norm (`scripts/calibrate_lambda.py`), so the same `c` means the
same gradient scale for every arm. For dynamic CKA, `c` is the ratio `r` itself.

`configs/train/` also holds baselines that are implemented and tested but were not run for the
paper: KL on the SFT batch (`kl.yaml`), cosine distance (`cosine.yaml`), an EMA teacher
(`cka_ema.yaml`) and LoRA (`lora.yaml`, `lora_cka.yaml`).

## Repository layout

```
configs/
  train/              one YAML per arm; _base.yaml documents every key and default
  experiments/        cka_main.yaml (every main run, the selection rules), dip.yaml (repetition experiment)
  data/               datasets: source, format, length, subset, split
  models/             the pinned base checkpoint; registry of the Ai2 models we benchmark
  benchmarks/         OLMES suites and settings; Ai2's reported OLMo 2 1B numbers
  chat_templates/     Ai2's SFT chat template
src/ckallm/           the library
  losses/             ce, kl, mse, cosine, cka; fixed and dynamic weighting
  training/           trainer, reproducibility record, gradient diagnostics, loggers
  data/               sources -> formats -> cached tokenised splits -> batch streams
  models/             model specs, teachers, adapters, the shared forward pass
  experiments.py      experiment manifest -> controlled runs
  analysis.py         per-instance scores, bootstrap intervals, seed statistics
  benchmarks/olmes.py OLMES launch commands and score parsing
scripts/              entry points (table below)
slurm/                Slurm job files
envs/olmes/           separate environment for the OLMES evaluation harness
tests/                pytest suite (CPU, tiny random OLMo 2)
results/              committed outputs; results/README.md says which file backs which result
docs/                 results summary, how to run everything, the OLMo 2 reproduction, the proposal
data/ checkpoints/ logs/   filled locally and git-ignored (data/eval/ holds the task manifests)
```

| Purpose | Scripts |
|---|---|
| Train | `train.py`, `train_pack.py`, `prepare_data.py`, `download_model.py`, `export_model.py` |
| Evaluate | `run_olmes.py`, `prepare_olmes_data.py`, `compare_olmes.py` |
| Run an experiment | `experiment.py` (expand a manifest, check the runs are controlled, submit, evaluate) |
| Tables and figures | `report.py`, `addendum_report.py`, `dip_report.py`, `paper_figures.py` |
| Calibration and diagnostics | `calibrate_lambda.py`, `loss_ratio.py`, `measure_losses.py` |
| Analyses | `mc_dip.py`, `answer_style.py`, `audit_overlap.py` |
| Checks | `smoke_test.py`, `gpu_smoke.sh`, `check_determinism.py`, `check_lineage.py`, `verify_venv.py` |
| One-off GPU jobs | `jobs/`: the calibration and pre-launch check jobs, as they were run |

## Getting started

```bash
source env.sh                     # uv, project-local Python, venv and Hugging Face cache
uv sync                           # Python 3.12, PyTorch 2.11
pytest                            # 93 tests, about two minutes on a CPU; downloads the OLMo 2 tokenizer
python scripts/paper_figures.py   # rebuilds results/figures/ from the committed tables
```

Training and evaluation ran through Slurm, one H100 or H200 GPU (80 GB or more) per run. A
two-epoch run takes 20 to 36 GPU-hours, plus about 5 GPU-hours of evaluation.
[`docs/RUNNING.md`](docs/RUNNING.md) covers the setup, the data, the evaluation environment,
the experiments and the reports.

```bash
python scripts/experiment.py configs/experiments/cka_main.yaml list             # every run and its status
python scripts/experiment.py configs/experiments/cka_main.yaml submit <stage>   # train (and score) a stage
python scripts/report.py configs/experiments/cka_main.yaml                      # tables and plots
```

## Base checkpoint

All runs start from, and anchor to, `allenai/OLMo-2-0425-1B` at branch
`stage2-ingredient3-step23852-tokens51B` (commit `f83cd641d4f00954eb25c781e0ac360debb3239e`),
the end of Ai2's pretraining and mid-training. The weights on that repository's `main` branch
are an unrelated training run and do not reproduce the published numbers
([`docs/RUNNING.md`](docs/RUNNING.md#base-checkpoint)).

## Documentation

| File | Contents |
|---|---|
| [`docs/RESULTS.md`](docs/RESULTS.md) | setup, protocol and every result, by finding |
| [`docs/RUNNING.md`](docs/RUNNING.md) | how to set up, train, evaluate and rebuild the tables and figures |
| [`results/README.md`](results/README.md) | what is in `results/` and which file backs which table or figure |
| [`results/experiments/main/PROCEDURE.md`](results/experiments/main/PROCEDURE.md) | the procedure written before the main runs: recipe check, calibration, selection rules |
| [`docs/OLMO2_REPRODUCTION.md`](docs/OLMO2_REPRODUCTION.md) | our reproduction of Ai2's published OLMo 2 1B results, and retention across Ai2's own post-training stages |
| [`docs/proposal.tex`](docs/proposal.tex) | the course proposal |
