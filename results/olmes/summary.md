# OLMES results

Protocol: OLMo 2 paper base-model evaluation (OLMES). Reported numbers: https://arxiv.org/abs/2501.00656v3.

## Reproduction of the paper

Δ = ours − reported; ✓ if |Δ| ≤ 1.0 point.

### base vs reported `final` (final base (stage 1 + mid-training); our student init and teacher)

| benchmark | reported | ours | Δ |  |
|---|---|---|---|---|
| MMLU | 44.3 | 44.4 | +0.1 | ✓ |
| ARC_C | 51.3 | 51.3 | -0.0 | ✓ |
| HSwag | 69.5 | 69.4 | -0.1 | ✓ |
| WinoG | 66.5 | 66.5 | +0.0 | ✓ |
| NQ | 20.8 | 20.9 | +0.1 | ✓ |
| DROP | 34.0 | 33.9 | -0.1 | ✓ |
| AGIEval | 36.3 | 36.0 | -0.3 | ✓ |
| GSM8K | 43.8 | 43.7 | -0.1 | ✓ |
| MMLU_Pro | 16.1 | 15.4 | -0.7 | ✓ |
| TriviaQA | 54.7 | 54.6 | -0.1 | ✓ |
| Avg | 43.7 | 43.6 | -0.1 | ✓ |

### base_hf_main vs reported `final` (weights on the HF main branch, an unrelated run (see README))

| benchmark | reported | ours | Δ |  |
|---|---|---|---|---|
| MMLU | 44.3 | 43.9 | -0.4 | ✓ |
| ARC_C | 51.3 | 50.4 | -0.9 | ✓ |
| HSwag | 69.5 | 68.3 | -1.2 | ✗ |
| WinoG | 66.5 | 65.8 | -0.7 | ✓ |
| NQ | 20.8 | 19.1 | -1.7 | ✗ |
| DROP | 34.0 | 35.3 | +1.3 | ✗ |
| AGIEval | 36.3 | 34.5 | -1.8 | ✗ |
| GSM8K | 43.8 | 37.7 | -6.1 | ✗ |
| MMLU_Pro | 16.1 | 15.4 | -0.7 | ✓ |
| TriviaQA | 54.7 | 56.2 | +1.5 | ✗ |
| Avg | 43.7 | 42.7 | -1.0 | ✗ |

### base_stage1 vs reported `stage1` (end of stage-1 pretraining, before mid-training)

| benchmark | reported | ours | Δ |  |
|---|---|---|---|---|
| MMLU | 26.9 | 26.9 | -0.0 | ✓ |
| ARC_C | 26.1 | 46.2 | +20.1 | ✗ |
| HSwag | 67.5 | 67.8 | +0.3 | ✓ |
| WinoG | 67.8 | 67.4 | -0.4 | ✓ |
| NQ | 16.1 | 16.1 | +0.0 | ✓ |
| DROP | 25.1 | 25.2 | +0.1 | ✓ |
| AGIEval | 24.5 | 24.4 | -0.1 | ✓ |
| GSM8K | 3.3 | 3.4 | +0.1 | ✓ |
| MMLU_Pro | 11.1 | 11.1 | -0.0 | ✓ |
| TriviaQA | 50.1 | 50.0 | -0.1 | ✓ |
| Avg | 31.9 | 33.8 | +1.9 | ✗ |

## Reproduction of the post-trained (instruct-suite) numbers

Reported: https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct (Instruct row = paper Table 23). AE2 and Safety need external judges and are not run, so averages use only the benchmarks measured.

### sft vs reported `sft`

| benchmark | reported | ours | Δ |  |
|---|---|---|---|---|
| AE2 | 2.4 | – | – |  |
| BBH | 32.8 | 32.8 | -0.0 | ✓ |
| DROP | 33.8 | 33.8 | -0.0 | ✓ |
| GSM8K | 52.1 | 51.9 | -0.2 | ✓ |
| IFEval | 50.5 | 48.1 | -2.4 | ✗ |
| MATH | 13.2 | 13.2 | -0.0 | ✓ |
| MMLU | 36.4 | 36.6 | +0.2 | ✓ |
| Safety | 93.2 | – | – |  |
| PopQA | 12.7 | 12.8 | +0.1 | ✓ |
| TruthfulQA | 42.1 | 42.1 | -0.0 | ✓ |
| Avg over the 8 measured | 34.2 | 33.9 | -0.3 | ✓ |

### dpo vs reported `dpo`

| benchmark | reported | ours | Δ |  |
|---|---|---|---|---|
| AE2 | 9.5 | – | – |  |
| BBH | 33.0 | 33.0 | -0.0 | ✓ |
| DROP | 34.5 | 34.5 | +0.0 | ✓ |
| GSM8K | 59.0 | 59.4 | +0.4 | ✓ |
| IFEval | 67.1 | 66.7 | -0.4 | ✓ |
| MATH | 14.1 | 14.4 | +0.3 | ✓ |
| MMLU | 39.9 | 39.2 | -0.7 | ✓ |
| Safety | 89.9 | – | – |  |
| PopQA | 12.3 | 12.3 | +0.0 | ✓ |
| TruthfulQA | 46.4 | 46.3 | -0.1 | ✓ |
| Avg over the 8 measured | 38.3 | 38.2 | -0.0 | ✓ |

### instruct vs reported `instruct`

| benchmark | reported | ours | Δ |  |
|---|---|---|---|---|
| AE2 | 9.1 | – | – |  |
| BBH | 35.0 | 34.7 | -0.3 | ✓ |
| DROP | 34.6 | 34.5 | -0.1 | ✓ |
| GSM8K | 68.3 | 67.4 | -0.9 | ✓ |
| IFEval | 70.1 | 70.4 | +0.3 | ✓ |
| MATH | 20.7 | 20.0 | -0.7 | ✓ |
| MMLU | 40.0 | 39.7 | -0.3 | ✓ |
| Safety | 87.6 | – | – |  |
| PopQA | 12.9 | 12.8 | -0.1 | ✓ |
| TruthfulQA | 48.7 | 48.6 | -0.1 | ✓ |
| Avg over the 8 measured | 41.3 | 41.0 | -0.3 | ✓ |

## Multiple-choice vs cloze formulation

OLMES scores ARC/HellaSwag/WinoGrande both ways and reports the better one.

| model | task | MC | cloze | reported (best) | chosen |
|---|---|---|---|---|---|
| base | arc_challenge | 51.3 | 46.8 | 51.3 | mc |
| base | hellaswag | 41.3 | 69.4 | 69.4 | rc |
| base | winogrande | 51.5 | 66.5 | 66.5 | rc |
| base_hf_main | arc_challenge | 50.4 | 46.0 | 50.4 | mc |
| base_hf_main | hellaswag | 43.2 | 68.3 | 68.3 | rc |
| base_hf_main | winogrande | 52.2 | 65.8 | 65.8 | rc |
| base_stage1 | arc_challenge | 26.1 | 46.2 | 46.2 | rc |
| base_stage1 | hellaswag | 25.5 | 67.8 | 67.8 | rc |
| base_stage1 | winogrande | 50.0 | 67.4 | 67.4 | rc |
| sft | arc_challenge | 50.4 | 43.7 | 50.4 | mc |
| sft | hellaswag | 47.1 | 68.3 | 68.3 | rc |
| sft | winogrande | 50.0 | 64.6 | 64.6 | rc |
| dpo | arc_challenge | 47.7 | 46.8 | 47.7 | mc |
| dpo | hellaswag | 44.8 | 72.6 | 72.6 | rc |
| dpo | winogrande | 50.7 | 64.0 | 64.0 | rc |
| rlvr1 | arc_challenge | 46.2 | 46.4 | 46.4 | rc |
| rlvr1 | hellaswag | 43.6 | 72.5 | 72.5 | rc |
| rlvr1 | winogrande | 50.4 | 64.9 | 64.9 | rc |
| instruct | arc_challenge | 47.6 | 47.5 | 47.6 | mc |
| instruct | hellaswag | 43.4 | 72.5 | 72.5 | rc |
| instruct | winogrande | 50.6 | 64.6 | 64.6 | rc |

## All models (paper benchmarks)

| model | MMLU | ARC_C | HSwag | WinoG | NQ | DROP | AGIEval | GSM8K | MMLU_Pro | TriviaQA | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 44.4 | 51.3 | 69.4 | 66.5 | 20.9 | 33.9 | 36.0 | 43.7 | 15.4 | 54.6 | 43.6 |
| base_hf_main | 43.9 | 50.4 | 68.3 | 65.8 | 19.1 | 35.3 | 34.5 | 37.7 | 15.4 | 56.2 | 42.7 |
| &nbsp;&nbsp;Δ vs base | -0.5 | -0.9 | -1.1 | -0.7 | -1.8 | +1.4 | -1.5 | -6.0 | +0.0 | +1.6 | -0.9 |
| base_stage1 | 26.9 | 46.2 | 67.8 | 67.4 | 16.1 | 25.2 | 24.4 | 3.4 | 11.1 | 50.0 | 33.8 |
| &nbsp;&nbsp;Δ vs base | -17.5 | -5.1 | -1.6 | +0.9 | -4.8 | -8.7 | -11.6 | -40.3 | -4.4 | -4.6 | -9.8 |
| sft | 43.5 | 50.4 | 68.3 | 64.6 | 17.2 | 33.2 | 36.2 | 42.8 | 16.9 | 48.1 | 42.1 |
| &nbsp;&nbsp;Δ vs base | -0.9 | -0.9 | -1.1 | -1.9 | -3.7 | -0.7 | +0.2 | -0.9 | +1.5 | -6.5 | -1.5 |
| dpo | 41.9 | 47.7 | 72.6 | 64.0 | 15.7 | 33.3 | 35.2 | 48.4 | 17.3 | 47.3 | 42.3 |
| &nbsp;&nbsp;Δ vs base | -2.5 | -3.6 | +3.2 | -2.5 | -5.2 | -0.6 | -0.8 | +4.8 | +1.9 | -7.3 | -1.3 |
| rlvr1 | 41.2 | 46.4 | 72.5 | 64.9 | 15.8 | 32.3 | 34.3 | 64.5 | 17.0 | 47.2 | 43.6 |
| &nbsp;&nbsp;Δ vs base | -3.2 | -4.9 | +3.1 | -1.7 | -5.1 | -1.6 | -1.7 | +20.8 | +1.6 | -7.4 | -0.0 |
| instruct | 42.1 | 47.6 | 72.5 | 64.6 | 15.6 | 32.4 | 34.8 | 66.8 | 17.1 | 47.2 | 44.1 |
| &nbsp;&nbsp;Δ vs base | -2.2 | -3.7 | +3.1 | -1.9 | -5.3 | -1.5 | -1.2 | +23.1 | +1.7 | -7.4 | +0.5 |

## Subsample seeds (base)

OLMES evaluates large tasks on 1000 sampled instances (seed 1234 in the paper). Tasks it doesn't subsample are identical across seeds (determinism check).

| task | seed 1234 (paper) | seed 1 | seed 2 | mean | all instances | instances (paper / all) |
|---|---|---|---|---|---|---|
| core_9mcqa::olmes | 65.4 | 65.3 | 65.7 | 65.5 | 65.3 | 18320 / 47280 |
| arc_challenge::olmes | 51.3 | 51.3 | 51.3 | 51.3 | 51.3 | 2344 / 2344 |
| arc_easy::olmes | 77.4 | 76.4 | 74.5 | 76.1 | 75.8 | 2000 / 4752 |
| boolq::olmes | 71.9 | 73.1 | 73.1 | 72.7 | 72.1 | 2000 / 6540 |
| coqa::olmes | 68.0 | 68.0 | 68.0 | 68.0 | 68.0 | 7983 / 7983 |
| csqa::olmes | 66.5 | 66.5 | 66.5 | 66.5 | 66.5 | 2442 / 2442 |
| drop::olmes | 33.9 | 38.0 | 39.3 | 37.1 | 37.9 | 1000 / 9536 |
| hellaswag::olmes | 69.4 | 71.3 | 70.7 | 70.5 | 69.0 | 2000 / 20084 |
| jeopardy::olmes | 64.3 | 64.3 | 64.3 | 64.3 | 64.3 | 2116 / 2116 |
| naturalqs::olmes | 20.9 | 23.1 | 22.2 | 22.1 | 21.9 | 1000 / 3610 |
| openbookqa::olmes | 53.4 | 53.4 | 53.4 | 53.4 | 53.4 | 1000 / 1000 |
| piqa::olmes | 74.6 | 75.2 | 77.7 | 75.8 | 76.4 | 2000 / 3676 |
| socialiqa::olmes | 57.4 | 54.3 | 57.8 | 56.5 | 56.6 | 2000 / 3908 |
| squad::olmes | 82.9 | 82.0 | 81.3 | 82.1 | 82.4 | 1000 / 10570 |
| winogrande::olmes | 66.5 | 66.5 | 66.5 | 66.5 | 66.5 | 2534 / 2534 |

## All models (other OLMES tasks)

| model | core_9mcqa | ARC_E | BoolQ | CSQA | OBQA | PIQA | SIQA | CoQA | SQuAD | Jeopardy | BBH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 65.4 | 77.4 | 71.9 | 66.5 | 53.4 | 74.6 | 57.4 | 68.0 | 82.9 | 64.3 | 31.5 |
| base_hf_main | 64.9 | 79.3 | 69.9 | 65.8 | 53.2 | 74.4 | 56.8 | 69.4 | 81.8 | 64.1 | 30.6 |
| base_stage1 | 64.1 | 75.9 | 68.0 | 68.7 | 53.0 | 75.3 | 54.2 | 70.2 | 75.1 | 62.4 | 29.9 |
| sft | 65.5 | 74.8 | 76.1 | 68.4 | 51.2 | 76.4 | 59.2 | 71.6 | 83.2 | 57.2 | 31.6 |
| dpo | 65.7 | 75.4 | 74.7 | 69.5 | 53.2 | 76.3 | 58.2 | 71.3 | 83.9 | 54.4 | 33.6 |
| rlvr1 | 65.6 | 76.0 | 74.7 | 70.5 | 51.2 | 76.9 | 57.6 | 70.0 | 83.9 | 53.8 | 33.6 |
| instruct | 65.8 | 76.5 | 74.4 | 70.4 | 52.0 | 76.5 | 57.5 | 68.6 | 83.5 | 53.2 | 35.1 |

