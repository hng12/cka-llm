# Running the experiments

How to set up the code, prepare the data, train and evaluate runs, and rebuild the tables and
figures. The results themselves are summarised in [RESULTS.md](RESULTS.md); what each file under
`results/` holds is in [`results/README.md`](../results/README.md).

Without a GPU you can run the tests and rebuild the paper's figures from the committed tables
([Setup](#setup), [Tables and figures](#tables-and-figures)). Everything else needs a Slurm
cluster.

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Base checkpoint](#base-checkpoint)
- [Data](#data)
- [Evaluation with OLMES](#evaluation-with-olmes)
- [Training a run](#training-a-run)
- [The experiments](#the-experiments)
- [Reference weights](#reference-weights)
- [Tables and figures](#tables-and-figures)
- [Checks](#checks)
- [Running on another cluster](#running-on-another-cluster)
- [How the trainer works](#how-the-trainer-works)
- [Extending](#extending)

## Requirements

- **GPU.** One GPU with at least 80 GB of memory per job. We trained on H200s and H100s and
  evaluated on H100s only.
- **Time.** A two-epoch run (13,434 steps) takes about 22 hours for SFT, 27 for CKA-mid and MSE,
  30 for CKA and 32 for CKA-PT on one H200. Scoring a run's three snapshots and its final model
  takes about 5 H100-hours more.
- **Disk.** About 21 GB for the tokenised training data and the evaluation data, the base
  model's weights, 2.4 GB per exported model, and while a run trains about 18 GB for its
  resumable state (twice that while a checkpoint is being saved).
- **Software.** [uv](https://docs.astral.sh/uv/) and Slurm. The training environment (Python
  3.12, PyTorch 2.11, transformers 5) and the evaluation environment (OLMES pins PyTorch 2.8
  and transformers 4) are separate uv projects with lock files.

## Setup

```bash
git clone https://github.com/hng12/cka-llm.git && cd cka-llm
source env.sh                           # uv, project-local Python and venv, Hugging Face cache in .hf_cache/
uv sync
python scripts/verify_venv.py           # optional: checks every installed file against its sha256
python scripts/download_model.py base   # cache the pinned base weights; GPU jobs run offline
python scripts/smoke_test.py            # CPU: loads the student and the frozen teacher, checks shapes and gradients
pytest                                  # 93 tests on a tiny random OLMo 2, about two minutes on a CPU
```

`env.sh` keeps the Python interpreter, the virtual environment and the Hugging Face cache
inside the repository (`.uv-python/`, `.venv/`, `.hf_cache/`), because the home directory on
our cluster's containers did not persist. Source it before anything else. `verify_venv.py`
exists because `uv sync` on a slow network filesystem can report a crashed install as complete.

`download_model.py` without arguments caches every model in `configs/models/registry.yaml`
(54 GB with Ai2's post-trained models); only `base` is needed to train.

## Base checkpoint

All runs start from, and anchor to, **`allenai/OLMo-2-0425-1B`, branch
`stage2-ingredient3-step23852-tokens51B`, commit
`f83cd641d4f00954eb25c781e0ac360debb3239e`**. It is pinned in
`configs/models/olmo2_1b_base.yaml`. It is the last step of Ai2's full recipe: stage 1
pretraining (4T tokens of OLMo-mix-1124), then stage 2 mid-training (50B tokens of
Dolmino-mix-1124) with the learning rate annealed to zero.

**Why not the repository's default `main` branch.** The weights on `main` are not part of the
published training lineage. We compared the median per-tensor cosine similarity (norm weights
excluded) against the official SFT model:

| `OLMo-2-0425-1B-SFT` vs | median cosine |
|---|---|
| `main` (a1847dff) | 0.000 |
| `stage1-step1907359-tokens4001B` (end of stage 1) | 0.967 |
| **`stage2-ingredient3-step23852-tokens51B`** (end of stage 2) | **0.995** |

`main` also has cosine ≈ 0.000 with the final stage-1 and stage-2 checkpoints, which agree with
each other at 0.977. So `main` is an independent training run, not a re-export. It does not
reproduce Ai2's published scores either, while the stage-2 checkpoint does
([OLMO2_REPRODUCTION.md](OLMO2_REPRODUCTION.md), section 2.3). The official SFT model was
fine-tuned from the stage-2 checkpoint, and the model card and Ai2's reply in
[HF discussion #1](https://huggingface.co/allenai/OLMo-2-0425-1B/discussions/1) name it as the
final model. Reproduce the comparison with `python scripts/check_lineage.py` (it downloads about
21 GB to `/tmp`).

Architecture: 16 layers, hidden size 2048, 16 heads, 4096 context, 100,352 vocabulary, 1.485B
parameters, untied embeddings. `output_hidden_states=True` returns 17 tensors (the embeddings,
then one per layer), and layer sets index into these.

## Data

Tokenise each dataset once, on CPUs. Training jobs run offline and find the result by its
fingerprint (`data/processed/<name>-<fingerprint>/`, which covers the data config, the tokenizer
and the chat template).

```bash
sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft.yaml         # the SFT mixture: 859,812 training conversations, 2,000 held out (~25 min)
sbatch slurm/prepare_data.sbatch configs/data/c4_val.yaml            # 1,981 C4 documents, scored at every trainer evaluation
sbatch slurm/prepare_data.sbatch configs/data/c4_train.yaml          # C4 documents for CKA-PT, replay and KL-PT
sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft_half.yaml    # a random half of the mixture, for the repetition experiment
sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft_100k.yaml    # 100k conversations, for the calibration student
sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft_smoke.yaml   # 2,000 conversations, for --smoke runs and GPU checks
```

The SFT mixture is `allenai/tulu-3-sft-olmo-2-mixture-0225` (866,138 conversations), rendered
with Ai2's chat template (`configs/chat_templates/tulu.jinja`), with the loss on assistant
tokens and sequences truncated at 4,096 tokens. 2,000 conversations are held out for
validation, and 4,326 that have no assistant token left after truncation are dropped.

## Evaluation with OLMES

All benchmarking uses Ai2's [OLMES](https://github.com/allenai/olmes), the harness behind the
numbers in the OLMo 2 paper (arXiv:2501.00656v3, Appendix A.1), pinned to commit `5a51f502`.

**Environment.** OLMES has its own uv project in `envs/olmes/`. `envs/olmes/build.sh` builds
the environment on local disk and packs it as `venv-olmes.tar` (about 3 minutes, needs
network); `envs/olmes/activate.sh` unpacks it once per node. The fixes our cluster needed are
documented in `envs/olmes/pyproject.toml`. `build.sh` also restores the task data files that
the OLMES wheel omits.

```bash
bash envs/olmes/build.sh                    # once
source envs/olmes/activate.sh               # the evaluation environment, not the training .venv
python scripts/prepare_olmes_data.py        # cache the base-model suites' data, write data/eval/olmes_manifest.json
python scripts/prepare_olmes_data.py --suites <suite ...> --manifest olmes_manifest_instruct.json   # other suites, e.g. the chat-format tasks
sbatch slurm/run_olmes.sbatch base          # a registry model on the OLMo 2 base-model suites; resubmit to resume
sbatch slurm/run_olmes.sbatch <run> --group retention --group learning --full --parallel 3   # one of our runs
python scripts/compare_olmes.py             # -> results/olmes/summary.md (Ai2's models against their reported scores)
```

A model is an entry of `configs/models/registry.yaml` (the base checkpoints and Ai2's
post-training chain `sft` → `dpo` → `rlvr1` → `instruct`), or the name of a training run:
`<run>` for its final model, `<run>@<step>` for a snapshot. Each suite writes
`results/olmes/<model>/<suite>/`; suites that already have `metrics.json` are skipped.

**Suite groups** (`configs/benchmarks/olmes.yaml`):

| Group | Tasks | Used for |
|---|---|---|
| `retention` | MMLU, ARC-Challenge, HellaSwag, TriviaQA, Natural Questions; the base model's few-shot format | every snapshot and final model |
| `learning` | IFEval, GSM8K; chat template | every snapshot and final model |
| `heldout` | AGIEval-English, MMLU-Pro | final models |
| `mc`, `gen` | the OLMo 2 paper's base-model suites (20 benchmarks) | reproducing Ai2's numbers |
| `instruct` | the OLMo 2 paper's post-trained suite (8 benchmarks) | reproducing Ai2's numbers |

Our runs are always scored on every instance (`--full`). The paper's protocol scores large
tasks on 1,000 sampled instances, which moves a single score by 1 to 5 points
([OLMO2_REPRODUCTION.md](OLMO2_REPRODUCTION.md), section 4.1).

**Settings.** `max_length` is 4096. The dtype is each checkpoint's stored dtype (fp32 for the
base checkpoints, bf16 for post-trained models), as in Ai2's runs. The batch size is fixed at 8
for every model, with smaller values for long generations. Jobs run offline with weights and
data cached beforehand.

**OLMES quirks.** `--limit 1` means 100% of the data, so `run_olmes.py` rejects it. OLMES's own
`::olmes:full` suites reference tasks that do not exist, so `--full` lifts the instance cap
instead. The launcher saves raw request dumps of about 1 GB per model, which `run_olmes.py`
deletes.

**Scores across machines.** For a fixed checkpoint OLMES is deterministic (fixed few-shot
examples, log-probability scoring, greedy decoding). We scored the base model on H100s of both
clusters we used: all ten tasks, 93 scores with their subtasks, agree to the last digit.

## Training a run

Every run is one YAML config. `configs/train/_base.yaml` documents each key and its default,
and the method configs override only what differs, so data order, batch, schedule, precision
and sequence length stay identical across methods.

```bash
sbatch slurm/train.sbatch configs/train/cka.yaml --smoke                               # 6-step check of the whole pipeline
sbatch slurm/train.sbatch configs/train/cka.yaml --set seed=1 losses.1.weight=0.165    # a full run
```

`--set key=value` overrides any config key. `seed` also sets the data order, so runs with the
same seed see identical batches and comparisons at a seed are paired.

A run writes `checkpoints/<run>/`: `config.yaml`, `run_info.jsonl`, `metrics.jsonl`, resumable
`checkpoints/`, `snapshots/step_N/` and `final/` (Hugging Face format with the chat template).
Resubmitting the same command resumes from the latest checkpoint. Fifteen minutes before the
Slurm time limit the trainer checkpoints and exits with code 75, and `slurm/train.sbatch`
resubmits itself. A non-finite loss or gradient stops the run before the update.

**Pausing.** `touch HOLD` in the repository root pauses every run: each checkpoints after its
current step and exits with code 76 without resubmitting. Delete the file and submit again to
continue.

**Experiment tracking.** Runs log to Weights & Biases (`loggers:` in `_base.yaml`) under names
that describe the setup, such as `SFT+CKA(0.165, all) | tulu3_sft | lr 3e-05, 2 ep | seed 0`.
Change the entity there, or set `WANDB_MODE=disabled`. Without a login a run logs offline
instead of failing. `checkpoints/<run>/metrics.jsonl` is written either way.

## The experiments

An experiment is a manifest: arms, shared settings, and stages that each expand into a small
grid of runs.

- `configs/experiments/cka_main.yaml`: every run of the main experiment, the evaluation plan and
  the selection rules, with a dated comment for each addition.
- `configs/experiments/dip.yaml`: the repetition experiment.

```bash
python scripts/experiment.py configs/experiments/cka_main.yaml list                  # every run and its status
python scripts/experiment.py configs/experiments/cka_main.yaml compute               # GPU-hour estimate
python scripts/experiment.py configs/experiments/cka_main.yaml submit noise_floor lr # train stages
python scripts/experiment.py configs/experiments/cka_main.yaml submit final --seeds 1 2 --dry-run
python scripts/experiment.py configs/experiments/cka_main.yaml evaluate              # submit any missing evaluation
```

Before anything is submitted, the launcher checks that all runs differ only in the arm, its
weight, the learning rate and the seed. Run names depend only on the configuration
(`main-cka-lr3e-05-c0.3-s1`), so a run shared by two stages trains once. Every snapshot (25%,
50% and 75% of training) and every final model submits its own OLMES job; `evaluate` submits
the ones that are missing, including the held-out group for final models.

| Stage | Runs | Name in the paper |
|---|---|---|
| `noise_floor` | SFT and CKA (*c* 0.3) at lr 3e-5, seeds 0 to 2 | noise floor |
| `lr` | SFT and CKA at lr 1.5e-5, 3e-5, 6e-5 | part of the sweeps |
| `curve_sft` | SFT at seven learning rates, 5e-6 to 6e-5 | sweeps |
| `curve_weight` | CKA, CKA-mid, MSE at *c* ∈ {0.03, 0.1, 0.3, 1, 3}, lr 3e-5 | sweeps |
| `curve_lr` | CKA, CKA-mid, MSE at lr 1.5e-5 and 6e-5, *c* 0.3 | sweeps |
| `final` | SFT, CKA, CKA-mid, MSE at their selected settings, seeds 0 to 2 | final comparison |
| `dynamic` | dynamic CKA at ratios 0.003, 0.01, 0.03 | dynamic CKA |
| `curve_pt`, `curve_pt_lr`, `curve_pt_hi` | CKA-PT on the same grid, plus *c* 10 | CKA-PT |
| `seeds_pt` | CKA-PT at *c* 3, seeds 1 and 2 | CKA-PT |
| `replay_screen`, `seeds_kl`, `seeds_replay` | replay and KL-PT on the same C4 text | CKA-PT controls |
| `repeat` (in `dip.yaml`) | SFT on new data throughout, and on a random half seen twice | repetition experiment |

The selection rule for the final comparison is in the manifest (`selection:`) and explained in
[`results/experiments/main/PROCEDURE.md`](../results/experiments/main/PROCEDURE.md), section 10.

**The keeper.** `sbatch slurm/keeper.sbatch` keeps an experiment going unattended: every four
hours it submits missing evaluations, relaunches runs whose job died, deletes the weights of
snapshots that are fully scored and regenerates the report.

**Launcher state.** The launcher records what it submitted in
`results/experiments/<name>/submissions.jsonl`, with retry counters next to it. These files are
git-ignored because they describe one checkout: `experiment.py resume` (which the keeper calls)
relaunches every recorded run that has no finished model in `checkpoints/`.

**Several runs per GPU.** `packing.runs_per_gpu` in a manifest puts that many runs into one GPU
job (`slurm/train_pack.sbatch`, `scripts/train_pack.py`). The noise-floor and learning-rate
runs started this way. It gave no speed-up for full runs, so the manifest now gives every run
its own GPU.

## Reference weights

Each arm's weight is `λ = c × λ_ref`. `λ_ref` is the median ratio of gradient norms
`‖∇L_CE‖ / ‖∇L_anchor‖` over 16 training batches, on every transformer block, measured at a
model that has already moved away from the base (at the base itself every anchor's gradient is
zero). That model is a short SFT run, 761 steps on 100k conversations:

```bash
sbatch --job-name=train-lam-sft-s0 slurm/train.sbatch configs/train/sft.yaml --set \
    data.train=configs/data/tulu3_sft_100k.yaml optim.lr=2.0e-5 train.epochs=1 \
    eval.every=200 eval.max_batches=null run_name=lam-sft-s0
```

The calibration jobs, as they were run:

```bash
sbatch slurm/gpu.sbatch bash scripts/jobs/calibrate_lambda.sh   # CKA 5.49, CKA-mid 3.09, MSE 1.79
sbatch slurm/gpu.sbatch bash scripts/jobs/cka_pt_setup.sh       # CKA-PT 7.83
sbatch slurm/gpu.sbatch bash scripts/jobs/replay_setup.sh       # replay 0.565, KL-PT 0.895
```

They write `results/calibration/grad_ratio_*.json` and skip outputs that already exist. The
manifest reads CKA, CKA-mid and MSE from `grad_ratio_lam-sft-s0.json` (`lambda_ref_file`) and
holds the other three as numbers.

`scripts/loss_ratio.py` reports how large the weighted anchor term is next to the cross-entropy
along a run (`results/calibration/cka_loss_ratio.json`). That is the quantity dynamic CKA holds
fixed, and it is how its three ratios were chosen.

## Tables and figures

```bash
python scripts/paper_figures.py                              # results/figures/: the paper's figures
python scripts/report.py configs/experiments/cka_main.yaml   # results/experiments/main/report.md, runs.csv, plots/
python scripts/addendum_report.py                            # results/experiments/main/addendum.md, addendum.csv
python scripts/dip_report.py                                 # results/experiments/dip/report.md, runs.csv, plots/
python scripts/compare_olmes.py                              # results/olmes/summary.md
```

What each needs:

| Script | Reads | Runs from a fresh clone |
|---|---|---|
| `paper_figures.py` | the committed tables (`runs.csv`, `addendum.csv`, `dip/runs.csv`) | yes; the images come out identical |
| `compare_olmes.py` | `results/olmes/*/*/metrics.json` | yes |
| `addendum_report.py`, `dip_report.py` | committed tables and metrics, plus trainer logs and per-instance predictions where present | yes, with `--out`; see below |
| `report.py` | `checkpoints/` (trainer logs) and the per-instance predictions of every run | no |
| `mc_dip.py`, `answer_style.py` | per-instance predictions | no |

Trainer logs and per-instance predictions are not in git (the predictions are large). A fresh
clone therefore cannot recompute the bootstrap intervals, the cross-entropy rows or the
learning-rate column of the committed reports. `addendum_report.py` and `dip_report.py` still
run there and leave those cells empty, so pass `--out <directory>` to keep them from
overwriting the committed reports.

## Checks

| Check | Command | Output |
|---|---|---|
| Unit and sanity tests on a tiny random OLMo 2 | `pytest` | - |
| Every arm trains, evaluates, snapshots, exports and resumes after a time-limit signal, on the real model | `sbatch slurm/gpu.sbatch bash scripts/gpu_smoke.sh` | `results/checks/smoke.json` |
| Determinism, `λ = 0` against SFT, anchors zero at the start, CKA precision | `python scripts/check_determinism.py` (run by `gpu_smoke.sh`) | `results/checks/determinism.json` |
| A stopped and resumed run matches an uninterrupted one exactly | `sbatch slurm/gpu.sbatch bash scripts/jobs/check_resume.sh` | `results/checks/resume_check.json` |
| 30 steps of CKA-mid and MSE on the real data before their runs | `sbatch slurm/gpu.sbatch bash scripts/jobs/check_arms.sh` | `results/checks/arm_check.json` |
| Benchmark instances that share a 13-token span with the SFT data | `python scripts/audit_overlap.py dump` (OLMES environment), then `scan` (training environment) | `results/overlap/` |

`ckallm.analysis.overlapping()` returns the overlapping instances, to re-score on clean
instances only. The checks and the bugs they caught before the main runs are listed in
[`PROCEDURE.md`](../results/experiments/main/PROCEDURE.md), sections 4 and 5.

## Running on another cluster

Cluster-specific settings are only in the `#SBATCH` headers of `slurm/*.sbatch`. They are the
ones we last used on two Yale clusters, so partitions and GPU types differ between files.
Set the partition, the GPU request, the QOS and the time limit in each file, and add
`#SBATCH --account=<account>` if needed.

- GPU jobs set `HF_HUB_OFFLINE=1`, so cache the model, the training data and the evaluation
  data before submitting.
- Keep every training run of one comparison on the same GPU type, and every evaluation on one
  GPU type: kernels differ across hardware.
- `env.sh` runs `module load uv` and ignores a failure; without that module, put uv on the
  `PATH` yourself.
- The job files unset variables inherited from an Apptainer container, which is how we
  submitted jobs. That is harmless elsewhere.

## How the trainer works

**A step.**
- Every loss returns a sum over its units (tokens or sequences) plus a count. The trainer
  divides by the total count over the whole optimizer step, so each loss is an exact per-step
  mean regardless of micro-batching or padding.
- Logits are computed only at scored positions and recomputed in chunks during the backward
  pass, so the 100k-vocabulary output is never fully materialised.
- CKA is computed in float32 outside autocast: under bf16 the Gram products lose about as much
  precision as the anchor's typical value.
- At each evaluation the trainer also logs the per-layer CKA between the student and its
  starting weights on held-out data (the similarity reported with the results).

**Reproducibility.** `checkpoints/<run>/run_info.jsonl` records, per job, the resolved config
and its fingerprint, every seed (Python, NumPy, PyTorch, CUDA, data order), the determinism
settings, the git commit and a copy of any uncommitted diff, library versions, GPU and driver,
model and tokenizer revisions, the chat template hash, and each dataset's source revision and
processed directory. Resumable checkpoints hold weights, optimizer, scheduler, RNG states, data
position, loss weighting and the teacher's state.

**Throughput** on one H200 with the defaults (128-sequence steps, micro-batches of 16, length
grouping within a step), measured 2026-10-25. The mixture has 613 tokens per conversation on
average, about 530M tokens per epoch:

| Method | Tokens/s | Peak memory | Hours per full epoch |
|---|---|---|---|
| SFT | 12,483 | 40 GB | 12 |
| KL | 9,643 | 43 GB | 15 |
| MSE | 9,962 | 54 GB | 15 |
| CKA (all layers) | 8,691 | 54 GB | 17 |
| CKA (middle layers) | 9,733 | 50 GB | 15 |
| LoRA | 10,592 | 28 GB | 14 |
| LoRA + CKA | 7,606 | 44 GB | 19 |

Two settings matter most. PyTorch's cuDNN attention backend re-plans for every new sequence
length, so `model.cudnn_attention` is off. Small unsorted micro-batches waste most of the GPU
on padding, which `batch.group_by_length: step` fixes without changing which examples a step
sees.

Limits: single-GPU training, and no sequence packing (examples are padded per micro-batch).

## Extending

Each part is a registry, so a new component is a decorated class plus a YAML entry, with no
trainer changes:

| To add | Register with (paths under `src/ckallm/`) | Used in a config as |
|---|---|---|
| a dataset source | `@SOURCES.register` in `data/sources.py` | `source: {type: ...}` |
| an example format | `@FORMATS.register` in `data/formats.py` | `format: {type: ...}` |
| a loss | subclass `Loss`, `@LOSSES.register` in `losses/` | `losses: [{type: ...}]` |
| a loss-weighting scheme | `@WEIGHTINGS.register` in `losses/weighting.py` | `weighting: {type: ...}` |
| a logger | `@LOGGERS.register` in `training/loggers.py` | `loggers: [{type: ...}]` |
| a teacher | `@TEACHERS.register` in `models/teachers.py` | `teacher: {type: ...}` |
| an adapter | `@ADAPTERS.register` in `models/adapters.py` | `model.adapter: {type: ...}` |
| a second data stream | a data config | `data.<name>:` and `stream: <name>` on a loss |
| a benchmark group | `groups:` in `configs/benchmarks/olmes.yaml` | `run_olmes.py --group <name>` |
| an arm or a stage | `methods:` and `stages:` in an experiment manifest | `experiment.py <manifest> submit <stage>` |
