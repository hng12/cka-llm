# Gram Anchoring and CKA for LLM Post-Training

CPSC 4880 final project (Henry Ng, Ethan Hao). See `plan.tex` for the proposal
and **[`results/RESULTS.md`](results/RESULTS.md) for benchmark results** (OLMo 2 1B
reproduction and retention across Ai2's post-training stages).

## Repository layout

```
configs/
  models/olmo2_1b_base.yaml     pinned base checkpoint used for training (repo, SHA, dtype, arch)
  models/registry.yaml          every model we benchmark, pinned by commit SHA
  data/*.yaml                   training datasets (source, format, length, subset, split)
  train/*.yaml                  training runs: _base.yaml (all defaults) + one file per method
  chat_templates/tulu.jinja     Ai2's SFT chat template, verbatim
  benchmarks/olmes.yaml         OLMES suites and settings (OLMo 2 paper protocol)
  benchmarks/olmo2_1b_reported.yaml  Ai2's reported OLMo 2 1B numbers we reproduce
envs/olmes/                     separate OLMES eval environment (pyproject, uv.lock,
                                build.sh -> venv-olmes.tar, activate.sh)
src/ckallm/                     importable package (installed editable by `uv sync`)
  config.py, registry.py        YAML configs (inherit + overrides); name -> class registries
  data/                         sources -> formats -> cached tokenised splits -> batch streams
  models/                       model specs, LoRA adapters, teachers, shared forward pass
  losses/                       ce, kl, mse, cosine, cka + loss weighting (fixed, ema_ratio)
  training/trainer.py           the training loop
  benchmarks/olmes.py           OLMES launch commands and score parsing
scripts/                        entry points: prepare_data, train, register_checkpoint,
                                run_olmes, compare_olmes, download_model, prepare_olmes_data, ...
slurm/                          train.sbatch (H200), prepare_data.sbatch (CPU),
                                run_olmes.sbatch (H100)
tests/                          pytest suite (CPU, tiny random OLMo 2): `pytest`
data/eval/                      OLMES eval data manifests (+ git-ignored caches)
data/processed/                 tokenised training datasets (git-ignored)
checkpoints/<run>/              training runs: config, metrics.jsonl, checkpoints/, final/ (git-ignored)
results/                        RESULTS.md and OLMES metrics (predictions git-ignored)
logs/                           Slurm logs (git-ignored)
```

## Base checkpoint

All runs start from, and anchor to, **`allenai/OLMo-2-0425-1B`, branch
`stage2-ingredient3-step23852-tokens51B`, commit
`f83cd641d4f00954eb25c781e0ac360debb3239e`**, loaded in bf16. It is pinned in
`configs/models/olmo2_1b_base.yaml`; load it through `ckallm.models.load_model`.

It is the last step of the full recipe: stage 1 pretraining (4T tokens of
OLMo-mix-1124), then stage 2 mid-training (50B tokens of Dolmino-mix-1124) with
the LR annealed to zero.

**Why not the repo's default `main` branch.** The weights on `main` are not
part of the published training lineage. We compared median per-tensor cosine
similarity (norm weights excluded) against the official SFT model:

| `OLMo-2-0425-1B-SFT` vs | median cosine |
|---|---|
| `main` (a1847dff) | 0.000 |
| `stage1-step1907359-tokens4001B` (end of stage 1) | 0.967 |
| **`stage2-ingredient3-step23852-tokens51B`** (end of stage 2) | **0.995** |

`main` also has cosine ≈ 0.000 with the final stage-1 and stage-2 checkpoints,
which agree with each other at 0.977. So `main` is an independent training
run, not a re-export, and its file hashes match none of the three stage-2
ingredients. It is still a competent model: its probe perplexities are similar,
with 70–83% top-1 agreement.

The official `OLMo-2-0425-1B-SFT`, trained on
`tulu-3-sft-olmo-2-mixture-0225` (our mixture), was fine-tuned from the
stage-2 ingredient-3 checkpoint. The model card and Ai2's corrected reply in
[HF discussion #1](https://huggingface.co/allenai/OLMo-2-0425-1B/discussions/1)
also name it as the final model. Using it means:

- our plain-SFT baseline can be checked against the public SFT model;
- the published stage-1/stage-2 intermediates are true ancestors of our
  student (for example for teacher variants);
- it is the end of the annealed schedule, normally the strongest point in that
  lineage and so the most signal for retention.

Reproduce with `python scripts/check_lineage.py`. It downloads about 21 GB to
`/tmp`.

Architecture: 16 layers, hidden size 2048, 16 heads, 4096 context, 100,352
vocab, 1.485B parameters, with untied embeddings. `output_hidden_states=True`
returns 17 tensors (embeddings, then one per layer), and the CKA layer set
indexes into these.

## Setup

```bash
source env.sh                      # uv, project-local Python/venv, HF cache in .hf_cache/
uv sync                            # first time only; slow on this NFS (≈48k small files,
                                   # ~0.4 s per file create)
python scripts/verify_venv.py      # sha256-checks every installed file (~10 s); uv can
                                   # report a crashed install as complete
python scripts/download_model.py   # cache the pinned weights
python scripts/smoke_test.py       # CPU: loads student + frozen teacher, checks shapes/grads
```

Everything lives inside the repo (`.venv/`, `.uv-python/`, `.hf_cache/`)
because `$HOME` inside the cluster's Claude/Apptainer container is ephemeral.


## Benchmarks (OLMES, the OLMo 2 paper's protocol)

All benchmarking uses Ai2's [OLMES](https://github.com/allenai/olmes), the
harness behind every number in the OLMo 2 paper (arXiv:2501.00656v3,
Appendix A.1), pinned to commit `5a51f502`. We run OLMES's own "OLMo 2 eval
suite":

| suite | tasks |
|---|---|
| `core_9mcqa::olmes` | ARC-C/E, BoolQ, CSQA, HellaSwag, OBQA, PIQA, SIQA, WinoGrande; 5-shot, best of MC and cloze |
| `mmlu:mc::olmes` | MMLU, 57 subjects, 5-shot, MC (macro average) |
| `olmo_2_generative::olmes` | CoQA, SQuAD, Jeopardy, Natural Questions, DROP (F1) |
| `olmo_2_heldout::olmes` | AGIEval-En (1-shot), BBH (3-shot CoT), GSM8K (8-shot CoT), MMLU-Pro (5-shot MC), TriviaQA |

Everything is scored from log-probabilities or greedy decoding without a chat
template, so base and post-trained models are on equal footing. The paper
reports 10 of these for the 1B model (Table 22; stage-1 numbers in Table 9).
They are stored in `configs/benchmarks/olmo2_1b_reported.yaml`, and
`scripts/compare_olmes.py` checks ours against them (±1 point).

Instance counts, splits, few-shot sources and subsampling all match the
paper's Table 20 exactly. For example: ARC-C 1172, HellaSwag 1000 of 10042,
MMLU 14042, MMLU-Pro 12032, TriviaQA 7993, GSM8K 1319. See
`data/eval/olmes_manifest.json`.

**Environment.** OLMES pins `torch 2.8`, `transformers <5`, `datasets <4` and
`numpy <2`, so it has its own uv project in `envs/olmes/`. This NFS creates
files at about 2.5/s, so `envs/olmes/build.sh` builds the 47k-file venv on
local disk and packs it as `venv-olmes.tar`; `envs/olmes/activate.sh` unpacks
it once per node (~10 s). Fixes needed for this cluster are documented in
`envs/olmes/pyproject.toml` (`pytrec_eval` fork, `pyarrow<26`,
`setuptools<82`). `build.sh` also restores the task data files that OLMES's
wheel omits.

**Settings** (`configs/benchmarks/olmes.yaml`). `max_length` is 4096, as in
OLMES's OLMo 2 alias; raw HF paths default to 2048. dtype is `auto`, each
checkpoint's stored dtype (fp32 base, bf16 post-trained), as in Ai2's runs.
Batch size is fixed at 8 for every model. OLMES's `auto` detection
underestimated memory and ran out of it on 32 GB RTX 5000 Ada cards.
Every job runs offline on an H100 (80 GB, `gpu_h100` partition), with
weights and data pre-cached.

**OLMES quirks to know.** `--limit 1` means 100% of the data (whole numbers
≥2 are counts; `run_olmes.py` rejects 1). The launcher always saves raw
request dumps (~1 GB per model), and `run_olmes.py` deletes them. The
`::olmes:full` suites are broken (see Seeds below).

```bash
source envs/olmes/activate.sh               # eval env (not the training .venv)
python scripts/download_model.py            # cache every registry model (offline jobs)
python scripts/prepare_olmes_data.py        # cache all eval data + write the manifest
sbatch slurm/run_olmes.sbatch base          # one model, all suites; resubmit to resume
sbatch slurm/run_olmes.sbatch sft --group mc
python scripts/compare_olmes.py             # -> results/olmes/summary.md
```

**Models** (`configs/models/registry.yaml`):
- `base`: the stage-2 final checkpoint we train from.
- `base_hf_main`: the unrelated weights on the HF `main` branch.
- `base_stage1`: the end of stage 1.
- Ai2's post-training chain: `sft` → `dpo` → `rlvr1` (GRPO) → `instruct`
  (GRPO).

Our KL, MSE, LoRA and CKA runs get added there once trained.

**Seeds.** For a fixed checkpoint, OLMES is deterministic: curated fixed
few-shot examples, log-prob scoring, greedy decoding. The only randomness is
which 1000 instances are drawn for large tasks (subsample seed 1234, as in the
paper). The `base` seed study reruns those suites with seeds 1 and 2 and with
`--full` (every instance) to measure that effect. OLMES's own `::olmes:full`
suites reference tasks that don't exist, so `--full` lifts the instance cap
instead. Seed variance for method
comparisons comes from training seeds: each method gets ≥3, each evaluated
once.

## Training

Every run is one YAML config. `configs/train/_base.yaml` documents each key
and its default, and method configs override only what differs, so data
order, batch, schedule, precision and sequence length stay identical across
methods.

| config | method |
|---|---|
| `sft.yaml` | plain SFT (cross-entropy) |
| `kl.yaml` | + KL to the frozen base |
| `mse.yaml`, `cosine.yaml` | + hidden-state matching to the frozen base |
| `lora.yaml` | LoRA SFT |
| `cka.yaml` | + (1 − linear CKA) to the frozen base, all layers (our method) |
| `cka_mid.yaml`, `cka_dynamic.yaml`, `cka_ema.yaml`, `lora_cka.yaml` | CKA variants: mid layers only, dynamically balanced weight, EMA teacher, LoRA student |

```bash
source env.sh
sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft.yaml              # tokenise once (CPU)
sbatch slurm/train.sbatch configs/train/cka.yaml --smoke                  # 6-step check
sbatch slurm/train.sbatch configs/train/cka.yaml --set seed=1             # resubmit to resume
python scripts/register_checkpoint.py cka_seed1                           # add to the model registry
sbatch slurm/run_olmes.sbatch cka_seed1 --full                            # retention (base suite)
sbatch slurm/run_olmes.sbatch cka_seed1 --group instruct                  # learning (post-trained suite)
```

`--set key=value` overrides any config key, e.g. `losses.1.weight=0.3`, and
`seed` changes the data order. Runs with the same seed see identical batches,
so method comparisons are paired.

**Experiment tracking (Weights & Biases).** Every run logs to
`henry-ng-yale-university/cka` (`loggers:` in `_base.yaml`), with a name that
describes it:

```
SFT+CKA(0.1, all) | tulu3_sft 100k | lr 2e-05, 1 ep | seed 0
LoRA-r16 SFT+CKA(0.1, all) | tulu3_sft 100k | lr 0.0002, 1 ep | seed 1
```

Runs are grouped by everything except the seed, so a setup's seeds appear
together. W&B receives metrics, the run config and system stats; it receives no
code, checkpoints or data. A resubmitted job resumes the same W&B run. One-time
setup: run `source env.sh && wandb login` in a normal (non-Claude) shell on a
login node, which stores your key in your home directory. If a node has no
login, the run logs offline instead of failing; upload it later with
`wandb sync checkpoints/<run>/wandb/offline-run-*`. Use `WANDB_MODE=disabled`
to turn it off for a job.

**How a step works.**
- Every loss returns a sum over its units (tokens or sequences) plus a count.
  The trainer divides by the total count over the whole optimizer step, so each
  loss is an exact per-step mean regardless of micro-batching or padding.
- Logits are computed only at scored positions, recomputed in chunks during
  backward, so the 100k-vocabulary output is never fully materialized.
- At each evaluation the trainer also logs representation drift: per-layer CKA
  between the student and its starting weights, on held-out data.

**Throughput** (one H200, defaults: 128-sequence steps, micro-batch 16, step
length grouping; measured 2026-10-25 with `scripts/profile_train.py`). The
estimates use the mixture's measured 613 tokens per conversation, about 530M
tokens per epoch:

| method | tokens/s | peak memory | ~h per 100k conversations | ~h per full epoch |
|---|---|---|---|---|
| SFT | 12,483 | 40 GB | 1.4 | 12 |
| KL | 9,643 | 43 GB | 1.8 | 15 |
| MSE | 9,962 | 54 GB | 1.7 | 15 |
| CKA (all layers) | 8,691 | 54 GB | 2.0 | 17 |
| CKA (mid layers) | 9,733 | 50 GB | 1.7 | 15 |
| LoRA | 10,592 | 28 GB | 1.6 | 14 |
| LoRA + CKA | 7,606 | 44 GB | 2.2 | 19 |

Two settings matter most. PyTorch's cuDNN attention backend re-plans for every
new sequence length (CPU-bound, ~1.1k tokens/s), so `model.cudnn_attention`
is off. Small, unsorted micro-batches waste most of the GPU on padding, which
`group_by_length: step` fixes without changing which examples each step sees.

**Extending.** Each part is a registry, so a new component is a decorated
class plus a YAML entry, with no trainer changes:

| to add | register with | used in config as |
|---|---|---|
| a dataset source (e.g. a new hub or file type) | `@SOURCES.register` in `data/sources.py` | `source: {type: ...}` |
| an example format | `@FORMATS.register` in `data/formats.py` | `format: {type: ...}` |
| a loss | subclass `Loss`, `@LOSSES.register` in `losses/` | `losses: [{type: ...}]` |
| a loss-weighting scheme | `@WEIGHTINGS.register` in `losses/weighting.py` | `weighting: {type: ...}` |
| an experiment logger | `@LOGGERS.register` in `training/loggers.py` | `loggers: [{type: ...}]` |
| a teacher (e.g. privileged context) | `@TEACHERS.register` in `models/teachers.py` | `teacher: {type: ...}` |
| an adapter | `@ADAPTERS.register` in `models/adapters.py` | `model.adapter: {type: ...}` |
| a second data stream (e.g. pretraining text to anchor on) | a data config | `data.<name>:` and `stream: <name>` on a loss |
| a benchmark suite | `groups:` in `configs/benchmarks/olmes.yaml` | `run_olmes.py --group <name>` |

Current limits: single-GPU training (OLMo 2 1B fits on one H100/H200;
multi-GPU would need care with the chunked logit recomputation), and no
sequence packing (examples are padded per micro-batch, with optional
length grouping).
