# Benchmark results: OLMo 2 1B (progress report, 2026-10-19)

**Legend.** **Reported** = a number published in the OLMo 2 paper
([arXiv:2501.00656v3](https://arxiv.org/abs/2501.00656v3), Tables 9, 22, 23).
**Measured** = a number we produced on our own GPU runs. Every table below
labels its columns this way.

## At a glance

| | count |
|---|---|
| Models evaluated (Measured) | 7 (3 base checkpoints + Ai2's 4 post-training stages) |
| Distinct benchmarks per model | 20 |
| Model × benchmark results, paper protocol (Measured) | **140** (7 × 20) |
| Extra results from the seed study (Measured, `base` only) | 42 (14 benchmarks × seeds 1 and 2 and all instances) |
| Extra results from the hardware check (Measured) | 35 (7 models × 5 generative benchmarks on a second GPU type) |
| OLMES task runs (counting MMLU's 57 subjects, BBH's 27, etc. separately) | 986 |
| Scored test instances | 675,667 |
| GPU jobs (successful) | 10 on H100 80GB, 16.4 GPU-hours total |
| Paper numbers we compared against (Reported) | 20 (10 benchmarks × 2 checkpoints) + 2 averages |
| … reproduced within ±1 point | **19 of 20**, plus the final model's average (43.6 vs 43.7). The 1 exception is a paper-side formatting inconsistency (§2.2). |

**Seeds per benchmark.**
- Every model was run once under the paper's protocol (subsample seed 1234).
- For `base`, the 14 benchmarks in the core-MC and generative suites were also
  run with seeds 1 and 2 (3 seeds total), plus once on all instances.
- MMLU and the held-out suite were run once, because OLMES uses their full
  test sets and the seed cannot change them.
- No training seeds exist yet, since nothing has been trained.

## 1. Setup

- **Harness.** Ai2's [OLMES](https://github.com/allenai/olmes) at commit
  `5a51f502`, the paper's own evaluation code. We follow the paper's base-model
  protocol (Appendix A.1): curated 5-shot prompts, log-probability scoring or
  greedy decoding, and no chat template. Instance counts, splits and few-shot
  sources match the paper's Table 20 exactly (`data/eval/olmes_manifest.json`).
- **Hardware / settings.** NVIDIA H100 80GB, fixed batch size 8,
  `max_length` 4096, each checkpoint's stored dtype (fp32 base, bf16
  post-trained). Jobs ran offline from pinned caches.
- **Models** (all pinned by commit in `configs/models/registry.yaml`):

| name | checkpoint | role | Reported numbers in paper? |
|---|---|---|---|
| `base` | OLMo-2-0425-1B @ stage2-ingredient3 (`f83cd641`) | final base; our training start point | yes (Table 22) |
| `base_stage1` | OLMo-2-0425-1B @ stage1-step1907359 (`9d3e4365`) | end of pretraining | yes (Table 9) |
| `base_hf_main` | OLMo-2-0425-1B @ HF `main` (`a1847dff`) | diagnostic: unrelated weights on `main` | no (checked against Table 22) |
| `sft` | OLMo-2-0425-1B-SFT (`0d85a3d0`) | Ai2 SFT | not on this suite |
| `dpo` | OLMo-2-0425-1B-DPO (`c4b04859`) | Ai2 SFT + DPO | not on this suite |
| `rlvr1` | OLMo-2-0425-1B-RLVR1 (`12cb3349`) | Ai2 DPO + GRPO | not on this suite |
| `instruct` | OLMo-2-0425-1B-Instruct (`48d788ec`) | Ai2 final model (second GRPO stage) | Table 23 (different suite, see §5) |

- **The 20 benchmarks** (four OLMES suites, the paper's full base-model evaluation):

| suite | benchmarks | format / metric | reported for the 1B? |
|---|---|---|---|
| `core_9mcqa::olmes` | ARC-Challenge, HellaSwag, WinoGrande | 5-shot, best of MC and cloze | **yes** |
| | ARC-Easy, BoolQ, CSQA, OpenBookQA, PIQA, SocialIQA | same | no (Measured only) |
| `mmlu:mc::olmes` | MMLU (57 subjects, macro average) | 5-shot MC | **yes** |
| `olmo_2_generative::olmes` | Natural Questions, DROP | 5-shot, F1 | **yes** |
| | CoQA, SQuAD, Jeopardy | F1 | no (Measured only) |
| `olmo_2_heldout::olmes` | AGIEval-English, GSM8K, MMLU-Pro, TriviaQA | 1-shot MC / 8-shot CoT EM / 5-shot MC / 5-shot F1 | **yes** |
| | BBH (27 tasks) | 3-shot CoT EM | no (Measured only) |

## 2. Reproduction of the paper

### 2.1 Final base model (`base`) vs Table 22: 10 of 10 reproduced

| benchmark | Reported (paper) | Measured (ours) | Δ | within ±1 |
|---|---|---|---|---|
| MMLU | 44.3 | 44.4 | +0.1 | ✓ |
| ARC-C | 51.3 | 51.3 | −0.0 | ✓ |
| HellaSwag | 69.5 | 69.4 | −0.1 | ✓ |
| WinoGrande | 66.5 | 66.5 | +0.0 | ✓ |
| Natural Questions | 20.8 | 20.9 | +0.1 | ✓ |
| DROP | 34.0 | 33.9 | −0.1 | ✓ |
| AGIEval-En | 36.3 | 36.0 | −0.3 | ✓ |
| GSM8K | 43.8 | 43.7 | −0.1 | ✓ |
| MMLU-Pro | 16.1 | 15.4 | −0.7 | ✓ |
| TriviaQA | 54.7 | 54.6 | −0.1 | ✓ |
| **Average** | **43.7** | **43.6** | **−0.1** | ✓ |

### 2.2 End of stage-1 pretraining (`base_stage1`) vs Table 9: 9 of 10 reproduced

| benchmark | Reported (paper) | Measured (ours) | Δ | within ±1 |
|---|---|---|---|---|
| MMLU | 26.9 | 26.9 | −0.0 | ✓ |
| ARC-C | 26.1 | 46.2 | +20.1 | ✗ (see note) |
| HellaSwag | 67.5 | 67.8 | +0.3 | ✓ |
| WinoGrande | 67.8 | 67.4 | −0.4 | ✓ |
| Natural Questions | 16.1 | 16.1 | +0.0 | ✓ |
| DROP | 25.1 | 25.2 | +0.1 | ✓ |
| AGIEval-En | 24.5 | 24.4 | −0.1 | ✓ |
| GSM8K | 3.3 | 3.4 | +0.1 | ✓ |
| MMLU-Pro | 11.1 | 11.1 | −0.0 | ✓ |
| TriviaQA | 50.1 | 50.0 | −0.1 | ✓ |
| **Average** | **31.9** | **33.8** | **+1.9** | ✗ (ARC-C only) |

**Note on ARC-C.** The paper's protocol reports the better of the
multiple-choice (MC) and cloze formats. Our Measured scores for this
checkpoint are MC **26.1** and cloze **46.2**. The paper's 26.1 is exactly
our MC score, so that one cell in Table 9 was reported MC-only. That matches
the paper's remark that this checkpoint "struggles to break out of random
performance for multiple-choice formatted tasks." Substituting the MC score
gives a Measured average of 31.8 vs the Reported 31.9.

### 2.3 Which weights did the paper evaluate? (`base_hf_main` vs Table 22)

The weights on the Hugging Face `main` branch do **not** reproduce Table 22
(Measured avg 42.7 vs Reported 43.7; GSM8K 37.7 vs 43.8; 6 of 10 outside
±1). The stage-2 checkpoint we pinned does (§2.1). This confirms that the
paper, and Ai2's post-trained models, used `stage2-ingredient3`, not the HF
`main` weights.

| benchmark | MMLU | ARC-C | HSwag | WinoG | NQ | DROP | AGIEval | GSM8K | MMLU-Pro | TQA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Reported (paper, final model) | 44.3 | 51.3 | 69.5 | 66.5 | 20.8 | 34.0 | 36.3 | 43.8 | 16.1 | 54.7 | 43.7 |
| Measured `base_hf_main` | 43.9 | 50.4 | 68.3 | 65.8 | 19.1 | 35.3 | 34.5 | 37.7 | 15.4 | 56.2 | 42.7 |

## 3. Retention through Ai2's post-training (all Measured)

The paper reports no base-suite numbers for the post-trained models, so all of
these are ours. The models are scored without a chat template, so the scores
measure how much of the base model's capability survives each stage.

### 3.1 Paper benchmarks (Measured)

| model | MMLU | ARC-C | HSwag | WinoG | NQ | DROP | AGIEval | GSM8K | MMLU-Pro | TQA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 44.4 | 51.3 | 69.4 | 66.5 | 20.9 | 33.9 | 36.0 | 43.7 | 15.4 | 54.6 | 43.6 |
| `sft` | 43.5 | 50.4 | 68.3 | 64.6 | 17.2 | 33.2 | 36.2 | 42.8 | 16.9 | 48.1 | 42.1 |
| `dpo` | 41.9 | 47.7 | 72.6 | 64.0 | 15.7 | 33.3 | 35.2 | 48.4 | 17.3 | 47.3 | 42.3 |
| `rlvr1` | 41.2 | 46.4 | 72.5 | 64.9 | 15.8 | 32.3 | 34.3 | 64.5 | 17.0 | 47.2 | 43.6 |
| `instruct` | 42.1 | 47.6 | 72.5 | 64.6 | 15.6 | 32.4 | 34.8 | 66.8 | 17.1 | 47.2 | 44.1 |

### 3.2 Change vs `base` (Measured)

| model | MMLU | ARC-C | HSwag | WinoG | NQ | DROP | AGIEval | GSM8K | MMLU-Pro | TQA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sft` | −0.9 | −0.9 | −1.1 | −1.9 | −3.7 | −0.7 | +0.2 | −0.9 | +1.5 | −6.5 | −1.5 |
| `dpo` | −2.5 | −3.6 | +3.2 | −2.5 | −5.2 | −0.6 | −0.8 | +4.8 | +1.9 | −7.3 | −1.3 |
| `rlvr1` | −3.2 | −4.9 | +3.1 | −1.7 | −5.1 | −1.6 | −1.7 | +20.8 | +1.6 | −7.4 | −0.0 |
| `instruct` | −2.2 | −3.7 | +3.1 | −1.9 | −5.3 | −1.5 | −1.2 | +23.1 | +1.7 | −7.4 | +0.5 |

### 3.3 The other 10 benchmarks (Measured; not reported for the 1B in the paper)

| model | core-9 avg | ARC-E | BoolQ | CSQA | OBQA | PIQA | SIQA | CoQA | SQuAD | Jeopardy | BBH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 65.4 | 77.4 | 71.9 | 66.5 | 53.4 | 74.6 | 57.4 | 68.0 | 82.9 | 64.3 | 31.5 |
| `base_stage1` | 64.1 | 75.9 | 68.0 | 68.7 | 53.0 | 75.3 | 54.2 | 70.2 | 75.1 | 62.4 | 29.9 |
| `base_hf_main` | 64.9 | 79.3 | 69.9 | 65.8 | 53.2 | 74.4 | 56.8 | 69.4 | 81.8 | 64.1 | 30.6 |
| `sft` | 65.5 | 74.8 | 76.1 | 68.4 | 51.2 | 76.4 | 59.2 | 71.6 | 83.2 | 57.2 | 31.6 |
| `dpo` | 65.7 | 75.4 | 74.7 | 69.5 | 53.2 | 76.3 | 58.2 | 71.3 | 83.9 | 54.4 | 33.6 |
| `rlvr1` | 65.6 | 76.0 | 74.7 | 70.5 | 51.2 | 76.9 | 57.6 | 70.0 | 83.9 | 53.8 | 33.6 |
| `instruct` | 65.8 | 76.5 | 74.4 | 70.4 | 52.0 | 76.5 | 57.5 | 68.6 | 83.5 | 53.2 | 35.1 |

**Takeaways for the CKA project.**
- **Forgetting is concentrated in closed-book factual recall:** TriviaQA
  −6.5 to −7.4, Natural Questions −3.7 to −5.3, and Jeopardy −7 to −11
  across the stages. That's the capability CKA anchoring should protect.
- **The 10-benchmark average hides that loss.** Instruct averages +0.5 only
  because GSM8K, a skill its post-training explicitly trains, rises +23. The
  retention metric should exclude post-training target tasks (e.g. GSM8K)
  and report them separately as new-task learning.

## 4. Robustness checks (Measured)

### 4.1 Seeds: only the subsampled tasks depend on them (`base`)

OLMES scores large tasks on 1,000 sampled instances (seed 1234 in the paper).
We reran with seeds 1 and 2 and on all instances.

| benchmark | seed 1234 (paper protocol) | seed 1 | seed 2 | mean of 3 seeds | all instances |
|---|---|---|---|---|---|
| core-9 average | 65.4 | 65.3 | 65.7 | 65.5 | 65.3 |
| ARC-Challenge | 51.3 | 51.3 | 51.3 | 51.3 | 51.3 |
| ARC-Easy | 77.4 | 76.4 | 74.5 | 76.1 | 75.8 |
| BoolQ | 71.9 | 73.1 | 73.1 | 72.7 | 72.1 |
| CSQA | 66.5 | 66.5 | 66.5 | 66.5 | 66.5 |
| HellaSwag | 69.4 | 71.3 | 70.7 | 70.5 | 69.0 |
| OpenBookQA | 53.4 | 53.4 | 53.4 | 53.4 | 53.4 |
| PIQA | 74.6 | 75.2 | 77.7 | 75.8 | 76.4 |
| SocialIQA | 57.4 | 54.3 | 57.8 | 56.5 | 56.6 |
| WinoGrande | 66.5 | 66.5 | 66.5 | 66.5 | 66.5 |
| CoQA | 68.0 | 68.0 | 68.0 | 68.0 | 68.0 |
| DROP | 33.9 | 38.0 | 39.3 | 37.1 | 37.9 |
| Jeopardy | 64.3 | 64.3 | 64.3 | 64.3 | 64.3 |
| Natural Questions | 20.9 | 23.1 | 22.2 | 22.1 | 21.9 |
| SQuAD | 82.9 | 82.0 | 81.3 | 82.1 | 82.4 |

- **Determinism.** Benchmarks OLMES does not subsample (ARC-C, CSQA, OBQA,
  WinoGrande, CoQA, Jeopardy) are identical across seeds.
- **Subsample noise.** Which 1,000 instances get drawn moves a single score
  by 1–5 points; DROP is 33.9 on the paper's sample but 37.9 on all 9,536
  instances.
- **Implication.** Comparisons between our training methods should score every
  model on all instances (`run_olmes.py --full`, ~1.5 GPU-hours per model) and
  use training seeds as replicates.

### 4.2 Hardware and batch size do not change results

Our first attempt ran on RTX 5000 Ada GPUs with OLMES's automatic batch size.
It crashed with out-of-memory errors on AGIEval, but its generative suite
finished. The same suite on H100 with batch size 8 gave **identical scores
for all 35 model × benchmark pairs** (Δ = 0.00). All 1,000 DROP generations
for `base` were word-for-word identical.

### 4.3 Multiple-choice vs cloze format (Measured)

The paper protocol reports the better of the two for ARC-C, HellaSwag and
WinoGrande.

| model | ARC-C MC / cloze | HellaSwag MC / cloze | WinoGrande MC / cloze |
|---|---|---|---|
| `base` | **51.3** / 46.8 | 41.3 / **69.4** | 51.5 / **66.5** |
| `base_stage1` | 26.1 / **46.2** | 25.5 / **67.8** | 50.0 / **67.4** |
| `base_hf_main` | **50.4** / 46.0 | 43.2 / **68.3** | 52.2 / **65.8** |
| `sft` | **50.4** / 43.7 | 47.1 / **68.3** | 50.0 / **64.6** |
| `dpo` | **47.7** / 46.8 | 44.8 / **72.6** | 50.7 / **64.0** |
| `rlvr1` | 46.2 / **46.4** | 43.6 / **72.5** | 50.4 / **64.9** |
| `instruct` | **47.6** / 47.5 | 43.4 / **72.5** | 50.6 / **64.6** |

## 5. What is left

**Paper results not yet reproduced.** The only other 1B numbers in the paper
are Table 23: `instruct` on the post-training ("instruct") suite, scored *with*
its chat template. That's OLMES's `tulu_3_dev` tasks plus a safety suite.

| | AE2 | BBH | DROP | GSM8K | IFEval | MATH | MMLU | Safety | PopQA | TQA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Reported (paper) | 9.1 | 35.0 | 34.6 | 68.3 | 70.1 | 20.7 | 40.0 | 87.6 | 12.9 | 48.7 | 42.7 |
| Measured (ours) | – | – | – | – | – | – | – | – | – | – | – |

8 of the 10 columns can run locally on our H100 setup. **AlpacaEval 2 (AE2)
needs an OpenAI judge model**, which means sending model outputs to an external
API (paid, and a data-leaving-the-cluster decision). **Safety** relies on judge
models that we have not set up yet. The same suite is also the natural
"new-task learning" measure for our own post-trained models.

**Benchmarks not yet run.**
- Our own post-training runs (plain SFT, KL, MSE, LoRA, CKA). They must be
  trained first, ideally with ≥3 training seeds each, then evaluated on all
  instances (`--full`).
- `--full` reruns of Ai2's post-trained models, so they share the low-noise
  protocol with our models.
- The Table 23 instruct suite, as above.

## Reproducing these results

```bash
source envs/olmes/activate.sh
sbatch slurm/run_olmes.sbatch <model>        # one model, all four suites (H100)
python scripts/compare_olmes.py              # regenerates results/olmes/summary.md
```

Raw results are in `results/olmes/<model>/<suite>/`: `metrics.json`,
per-task metrics and `run_info.json` (GPU, job ID, timing). Per-instance
predictions are kept on disk but not committed. The RTX 5000 Ada generative
results used in §4.2 are in `results/olmes_rtx5000_autobatch/`.
