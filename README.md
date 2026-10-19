# Gram Anchoring and CKA for LLM Post-Training

CPSC 4880 final project (Henry Ng, Ethan Hao). See `plan.tex` for the proposal
and **[`results/RESULTS.md`](results/RESULTS.md) for benchmark results** (OLMo 2 1B
reproduction and retention across Ai2's post-training stages).

## Repository layout

```
configs/
  models/olmo2_1b_base.yaml     pinned base checkpoint used for training (repo, SHA, dtype, arch)
  models/registry.yaml          every model we benchmark, pinned by commit SHA
  benchmarks/olmes.yaml         OLMES suites and settings (OLMo 2 paper protocol)
  benchmarks/olmo2_1b_reported.yaml  the paper's OLMo 2 1B numbers we reproduce
envs/olmes/                     separate OLMES eval environment (pyproject, uv.lock,
                                build.sh -> venv-olmes.tar, activate.sh)
src/ckallm/                     importable package (installed editable by `uv sync`)
  paths.py                      repo-relative locations used everywhere
  models/                       load the base checkpoint as student or frozen teacher
  benchmarks/olmes.py           OLMES launch commands and score parsing
  data/                         SFT mixture loading/tokenisation (next)
scripts/                        entry points (download_model, run_olmes, compare_olmes,
                                prepare_olmes_data, smoke_test, check_lineage, verify_venv)
slurm/run_olmes.sbatch          GPU benchmark job (H100, offline)
data/eval/                      OLMES eval data: olmes_manifest.json (committed),
                                hf_datasets/ hf_modules/ caches (git-ignored)
data/raw, data/processed        training datasets (contents git-ignored)
checkpoints/                    post-trained models, one dir per run (git-ignored)
results/olmes/<model>/<suite>/  OLMES metrics + run_info.json (predictions git-ignored)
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
