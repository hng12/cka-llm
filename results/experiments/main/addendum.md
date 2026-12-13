# Addendum: cka_pt across seeds, its controls, dynamically weighted CKA, and stage IV

Generated 2026-12-12T20:30 by `scripts/addendum_report.py`. 13,434 steps, lr 3e-5 in sections 1-3; scores are OLMES primary scores on every instance, in points; CE in nats per token. A seed fixes the order of the SFT data, so runs of the same seed are paired.

![Learning against retention at 100% of training](plots/addendum.png)

The figure shows the models at 100% of training (top: section 1 and 2; bottom: section 3).

## Runs

| run | exports scored | held-out tasks scored | trained on |
|---|---|---|---|
| `main-cka_dynamic-lr3e-05-c0.003-s0` | 25%, 50%, 75%, 100% | yes | r4507u05n01.misha.ycrc.yale.edu |
| `main-cka_dynamic-lr3e-05-c0.01-s0` | 25%, 50%, 75%, 100% | yes | r4516u08n01.misha.ycrc.yale.edu |
| `main-cka_dynamic-lr3e-05-c0.03-s0` | 25%, 50%, 75%, 100% | yes | r817u09n07.misha.ycrc.yale.edu |
| `main-cka_pt-lr3e-05-c3-s0` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-cka_pt-lr3e-05-c3-s1` | 25%, 50% | no | r817u23n06.misha.ycrc.yale.edu |
| `main-cka_pt-lr3e-05-c3-s2` | 25%, 50% | no | r817u35n06.misha.ycrc.yale.edu |
| `main-kl_pt-lr3e-05-c3-s0` | 25% | no | not in this checkout |
| `main-kl_pt-lr3e-05-c3-s1` | 25%, 50% | no | r817u23n06.misha.ycrc.yale.edu |
| `main-replay-lr3e-05-c0.3-s0` | 25% | no | not in this checkout |
| `main-replay-lr3e-05-c0.3-s1` | 25%, 50% | no | r4516u16n01.misha.ycrc.yale.edu |
| `main-sft-lr3e-05-s0` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-sft-lr3e-05-s1` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-sft-lr3e-05-s2` | 25%, 50%, 75%, 100% | yes | not in this checkout |

## 1. cka_pt (c 3) against plain SFT, paired by seed

**At 100% of training** (seeds 0). Difference = cka_pt − SFT, then each seed's, then a 95% t interval over the seed pairs.

|  | SFT | cka_pt | difference | by seed | 95% interval |
|---|---|---|---|---|---|
| **learning** | 50.6 | 52.0 | +1.4 | +1.4 | - |
| GSM8K | 51.8 | 52.9 | +1.1 | +1.1 | - |
| IFEval | 49.4 | 51.0 | +1.7 | +1.7 | - |
| **retention** | 45.2 | 45.5 | +0.4 | +0.4 | - |
| MMLU | 43.9 | 44.6 | +0.7 | +0.7 | - |
| ARC-C | 50.8 | 50.9 | +0.2 | +0.2 | - |
| HellaSwag | 68.3 | 67.8 | -0.5 | -0.5 | - |
| NQ | 17.7 | 18.7 | +1.1 | +1.1 | - |
| TriviaQA | 48.2 | 51.0 | +2.8 | +2.8 | - |
| **held-out retention** | 33.4 | 34.3 | +0.9 | +0.9 | - |
| AGIEval-En | 35.7 | 35.2 | -0.5 | -0.5 | - |
| MMLU-Pro | 16.4 | 16.8 | +0.3 | +0.3 | - |
| SFT CE | 0.867 | 0.868 | +0.001 | +0.001 | - |
| C4 CE | 2.929 | 2.813 | -0.116 | -0.116 | - |

**At 75% of training** (seeds 0). Difference = cka_pt − SFT, then each seed's, then a 95% t interval over the seed pairs.

|  | SFT | cka_pt | difference | by seed | 95% interval |
|---|---|---|---|---|---|
| **learning** | 49.6 | 51.4 | +1.9 | +1.9 | - |
| GSM8K | 51.9 | 52.6 | +0.8 | +0.8 | - |
| IFEval | 47.3 | 50.3 | +3.0 | +3.0 | - |
| **retention** | 45.3 | 45.6 | +0.3 | +0.3 | - |
| MMLU | 44.3 | 44.4 | +0.1 | +0.1 | - |
| ARC-C | 51.5 | 51.0 | -0.4 | -0.4 | - |
| HellaSwag | 68.1 | 68.0 | -0.2 | -0.2 | - |
| NQ | 17.5 | 19.0 | +1.5 | +1.5 | - |
| TriviaQA | 48.7 | 50.8 | +2.1 | +2.1 | - |
| SFT CE | 0.880 | 0.881 | +0.001 | +0.001 | - |
| C4 CE | 2.929 | 2.816 | -0.113 | -0.113 | - |

**At 50% of training** (seeds 0, 1, 2). Difference = cka_pt − SFT, then each seed's, then a 95% t interval over the seed pairs.

|  | SFT | cka_pt | difference | by seed | 95% interval |
|---|---|---|---|---|---|
| **learning** | 46.4 ± 0.1 | 47.9 ± 0.4 | +1.5 | +1.9, +1.5, +1.1 | [+0.5, +2.5] |
| GSM8K | 47.0 ± 1.6 | 48.5 ± 0.3 | +1.5 | +3.3, +1.4, -0.2 | [-2.8, +5.7] |
| IFEval | 45.8 ± 1.5 | 47.3 ± 0.6 | +1.5 | +0.6, +1.7, +2.4 | [-0.8, +3.9] |
| **retention** | 43.3 ± 0.3 | 44.8 ± 0.5 | +1.5 | +1.7, +1.6, +1.1 | [+0.7, +2.3] |
| MMLU | 42.8 ± 0.7 | 44.0 ± 0.8 | +1.2 | +1.3, +1.4, +1.0 | [+0.7, +1.7] |
| ARC-C | 47.8 ± 1.2 | 48.8 ± 1.2 | +1.1 | +1.6, +1.5, +0.1 | [-1.1, +3.2] |
| HellaSwag | 65.3 ± 0.2 | 67.8 ± 0.1 | +2.5 | +2.8, +2.5, +2.3 | [+1.9, +3.2] |
| NQ | 17.4 ± 0.2 | 18.5 ± 0.1 | +1.2 | +1.3, +1.1, +1.1 | [+0.8, +1.5] |
| TriviaQA | 48.3 ± 0.3 | 51.0 ± 0.1 | +2.6 | +2.4, +3.0, +2.5 | [+1.8, +3.5] |
| SFT CE | 0.894 ± 0.001 | 0.894 ± 0.001 | +0.000 | +0.000, +0.001, -0.000 | [-0.001, +0.001] |
| C4 CE | 2.911 ± 0.008 | 2.812 ± 0.001 | -0.099 | -0.093, -0.109, -0.094 | [-0.121, -0.077] |

**At 25% of training** (seeds 0, 1, 2). Difference = cka_pt − SFT, then each seed's, then a 95% t interval over the seed pairs.

|  | SFT | cka_pt | difference | by seed | 95% interval |
|---|---|---|---|---|---|
| **learning** | 44.0 ± 0.7 | 44.5 ± 1.0 | +0.5 | +0.0, +1.1, +0.3 | [-0.8, +1.8] |
| GSM8K | 44.3 ± 1.2 | 45.0 ± 2.2 | +0.7 | -0.5, +0.7, +2.0 | [-2.3, +3.7] |
| IFEval | 43.7 ± 1.0 | 43.9 ± 0.4 | +0.2 | +0.6, +1.5, -1.3 | [-3.3, +3.8] |
| **retention** | 43.6 ± 0.6 | 45.0 ± 0.1 | +1.4 | +1.9, +1.4, +0.8 | [+0.1, +2.6] |
| MMLU | 43.1 ± 1.0 | 43.8 ± 0.7 | +0.7 | +1.0, +0.6, +0.4 | [-0.2, +1.5] |
| ARC-C | 48.5 ± 1.1 | 50.0 ± 0.9 | +1.5 | +3.7, +0.9, -0.3 | [-3.5, +6.4] |
| HellaSwag | 65.3 ± 0.2 | 67.6 ± 0.2 | +2.3 | +1.8, +2.2, +2.7 | [+1.1, +3.4] |
| NQ | 17.5 ± 0.7 | 18.5 ± 0.3 | +1.0 | +0.9, +1.7, +0.5 | [-0.5, +2.6] |
| TriviaQA | 49.4 ± 0.4 | 51.0 ± 0.2 | +1.6 | +1.7, +1.9, +1.2 | [+0.7, +2.5] |
| SFT CE | 0.940 ± 0.001 | 0.937 ± 0.001 | -0.002 | -0.002, -0.002, -0.003 | [-0.003, -0.001] |
| C4 CE | 2.928 ± 0.007 | 2.810 ± 0.000 | -0.118 | -0.126, -0.115, -0.113 | [-0.135, -0.101] |

## 2. cka_pt against its controls on the same C4 text

**Seed 0 at 25% of training.**

|  | sft | cka_pt c 3 | kl_pt c 3 | replay c 0.3 |
|---|---|---|---|---|
| **learning** | 43.3 | 43.3 | 45.3 | 43.8 |
| GSM8K | 42.9 | 42.5 | 46.7 | 43.9 |
| IFEval | 43.6 | 44.2 | 43.8 | 43.6 |
| **retention** | 43.1 | 44.9 | 45.7 | 44.7 |
| MMLU | 42.2 | 43.2 | 43.4 | 43.2 |
| ARC-C | 47.3 | 50.9 | 51.1 | 49.8 |
| HellaSwag | 65.5 | 67.3 | 68.3 | 67.1 |
| NQ | 17.3 | 18.2 | 19.9 | 18.6 |
| TriviaQA | 49.6 | 51.2 | 53.1 | 51.1 |
| SFT CE | 0.938 | 0.936 | 0.935 | 0.937 |
| C4 CE | 2.936 | 2.810 | 2.764 | 2.722 |

Differences, with a 95% paired bootstrap interval over instances where both models' predictions are present:

|  | learning | retention | held-out retention |
|---|---|---|---|
| cka_pt − kl_pt | -1.9 | -0.7 | - |
| cka_pt − replay | -0.4 | +0.2 | - |
| cka_pt − sft | +0.0 | +1.9 | - |

**Seed 1 at 50% of training.**

|  | sft | cka_pt c 3 | kl_pt c 3 | replay c 0.3 |
|---|---|---|---|---|
| **learning** | 46.5 | 48.0 | 47.5 | 46.2 |
| GSM8K | 47.4 | 48.7 | 48.9 | 47.8 |
| IFEval | 45.7 | 47.3 | 46.0 | 44.5 |
| **retention** | 42.9 | 44.6 | 45.3 | 44.3 |
| MMLU | 42.4 | 43.8 | 43.4 | 43.1 |
| ARC-C | 46.4 | 48.0 | 49.2 | 48.6 |
| HellaSwag | 65.4 | 67.9 | 68.3 | 67.6 |
| NQ | 17.6 | 18.6 | 20.1 | 18.0 |
| TriviaQA | 48.0 | 51.0 | 53.5 | 50.0 |
| SFT CE | 0.893 | 0.894 | 0.897 | 0.892 |
| C4 CE | 2.921 | 2.811 | 2.760 | 2.707 |

Differences, with a 95% paired bootstrap interval over instances where both models' predictions are present:

|  | learning | retention | held-out retention |
|---|---|---|---|
| cka_pt − kl_pt | +0.6 [-1.3, +2.3] | -0.7 [-1.1, -0.3] | - |
| cka_pt − replay | +1.9 [-0.1, +3.9] | +0.2 [-0.3, +0.7] | - |
| cka_pt − sft | +1.5 | +1.6 | - |

**Seed 1 at 25% of training.**

|  | sft | cka_pt c 3 | kl_pt c 3 | replay c 0.3 |
|---|---|---|---|---|
| **learning** | 44.0 | 45.1 | 45.5 | 45.3 |
| GSM8K | 45.3 | 46.0 | 45.8 | 44.7 |
| IFEval | 42.7 | 44.2 | 45.3 | 46.0 |
| **retention** | 43.5 | 44.9 | 45.0 | 44.2 |
| MMLU | 43.0 | 43.6 | 43.1 | 43.2 |
| ARC-C | 48.8 | 49.7 | 48.8 | 47.6 |
| HellaSwag | 65.3 | 67.6 | 68.4 | 67.4 |
| NQ | 16.9 | 18.7 | 19.9 | 18.6 |
| TriviaQA | 49.0 | 50.9 | 53.3 | 50.4 |
| SFT CE | 0.940 | 0.938 | 0.937 | 0.938 |
| C4 CE | 2.926 | 2.810 | 2.765 | 2.722 |

Differences, with a 95% paired bootstrap interval over instances where both models' predictions are present:

|  | learning | retention | held-out retention |
|---|---|---|---|
| cka_pt − kl_pt | -0.4 [-2.3, +1.5] | -0.1 [-0.6, +0.3] | - |
| cka_pt − replay | -0.2 [-2.2, +1.8] | +0.7 [+0.2, +1.2] | - |
| cka_pt − sft | +1.1 | +1.4 | - |

## 3. CKA with a dynamically balanced weight against fixed weights (seed 0)

All-layer CKA on the SFT batch in both. Fixed: one weight λ = c × λ_ref for the whole run. Dynamic (`cka_dynamic`): the weight is reset every step so that the weighted CKA term stays at the given ratio of the running CE, which applies the anchor at full strength from the first steps, where a fixed weight is still weak. The ratio column puts both on one scale.

**The anchor's share of the loss**: weighted CKA term over CE, averaged after step 1,000 and at single steps (`scripts/loss_ratio.py`; `-` until the run is that far), then the weight itself.

| run | mean ratio | at 20 | at 100 | at 1,000 | at 3,358 | at 6,717 | at 13,430 | λ at 100 | λ at 3,358 | λ at 13,430 | last logged step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed, c 0.03 | 0.0030 | 0.0004 | 0.0010 | 0.0019 | 0.0028 | 0.0034 | 0.0031 | 0.165 | 0.165 | 0.165 | 13,434 |
| fixed, c 0.1 | 0.0073 | 0.0011 | 0.0026 | 0.0049 | 0.0070 | 0.0082 | 0.0073 | 0.549 | 0.549 | 0.549 | 13,434 |
| fixed, c 0.3 | 0.0154 | 0.0029 | 0.0052 | 0.0109 | 0.0150 | 0.0173 | 0.0150 | 1.65 | 1.65 | 1.65 | 13,434 |
| fixed, c 1 | 0.0311 | 0.0060 | 0.0102 | 0.0230 | 0.0312 | 0.0349 | 0.0290 | 5.49 | 5.49 | 5.49 | 13,434 |
| fixed, c 3 | 0.0524 | 0.0065 | 0.0148 | 0.0443 | 0.0550 | 0.0582 | 0.0446 | 16.5 | 16.5 | 16.5 | 13,434 |
| dynamic, ratio 0.003 | 0.0030 | 0.0055 | 0.0077 | 0.0029 | 0.0033 | 0.0037 | 0.0028 | 6.38 | 0.217 | 0.158 | 13,434 |
| dynamic, ratio 0.01 | 0.0101 | 0.0135 | 0.0223 | 0.0098 | 0.0110 | 0.0123 | 0.0092 | 72.5 | 1.13 | 0.86 | 13,434 |
| dynamic, ratio 0.03 | 0.0304 | 0.0547 | 0.0809 | 0.0293 | 0.0323 | 0.0361 | 0.0274 | 317 | 6.41 | 5.37 | 13,434 |

**At 100% of training.**

|  | SFT | fixed, c 0.03 | fixed, c 0.1 | fixed, c 0.3 | fixed, c 1 | fixed, c 3 | dynamic, ratio 0.003 | dynamic, ratio 0.01 | dynamic, ratio 0.03 |
|---|---|---|---|---|---|---|---|---|---|
| **learning** | 50.6 | 50.5 | 50.1 | 48.0 | 47.2 | 42.7 | 50.4 | 49.2 | 44.6 |
| GSM8K | 51.8 | 51.6 | 51.8 | 51.5 | 51.3 | 48.8 | 52.0 | 51.8 | 50.3 |
| IFEval | 49.4 | 49.4 | 48.4 | 44.5 | 43.1 | 36.6 | 48.8 | 46.6 | 39.0 |
| **retention** | 45.2 | 45.2 | 45.1 | 45.3 | 45.1 | 45.3 | 45.1 | 45.3 | 45.0 |
| MMLU | 43.9 | 43.9 | 43.5 | 43.9 | 43.7 | 44.2 | 43.6 | 43.9 | 43.8 |
| ARC-C | 50.8 | 50.8 | 50.3 | 50.6 | 49.4 | 50.3 | 50.7 | 50.3 | 49.4 |
| HellaSwag | 68.3 | 68.2 | 68.3 | 68.4 | 68.5 | 68.0 | 68.4 | 68.4 | 68.5 |
| NQ | 17.7 | 17.7 | 18.2 | 18.2 | 18.6 | 18.9 | 17.9 | 18.4 | 18.4 |
| TriviaQA | 48.2 | 48.2 | 48.9 | 49.5 | 50.2 | 50.7 | 48.5 | 49.0 | 50.2 |
| **held-out retention** | 33.4 | 33.5 | 33.5 | 33.9 | 34.1 | 34.4 | 33.3 | 33.8 | 34.2 |
| AGIEval-En | 35.7 | 36.0 | 35.2 | 36.0 | 35.8 | 36.2 | 35.3 | 36.2 | 36.4 |
| MMLU-Pro | 16.4 | 16.5 | 16.3 | 16.1 | 16.3 | 16.2 | 16.1 | 16.2 | 15.9 |
| SFT CE | 0.867 | 0.868 | 0.868 | 0.869 | 0.873 | 0.883 | 0.868 | 0.869 | 0.874 |
| C4 CE | 2.929 | 2.932 | 2.922 | 2.909 | 2.878 | 2.920 | 2.936 | 2.932 | 2.890 |

**At 75% of training.**

|  | SFT | fixed, c 0.03 | fixed, c 0.1 | fixed, c 0.3 | fixed, c 1 | fixed, c 3 | dynamic, ratio 0.003 | dynamic, ratio 0.01 | dynamic, ratio 0.03 |
|---|---|---|---|---|---|---|---|---|---|
| **learning** | 49.6 | 49.3 | 49.6 | 48.8 | 45.5 | 43.1 | 50.2 | 48.2 | 47.2 |
| GSM8K | 51.9 | 50.7 | 51.1 | 51.6 | 49.7 | 48.2 | 50.0 | 51.1 | 50.6 |
| IFEval | 47.3 | 47.9 | 48.1 | 46.0 | 41.2 | 38.1 | 50.3 | 45.3 | 43.8 |
| **retention** | 45.3 | 45.2 | 45.4 | 45.4 | 45.6 | 45.1 | 45.3 | 45.5 | 45.2 |
| MMLU | 44.3 | 44.0 | 43.9 | 44.0 | 44.3 | 44.3 | 44.0 | 44.0 | 44.1 |
| ARC-C | 51.5 | 51.4 | 51.5 | 51.0 | 50.9 | 50.5 | 51.1 | 51.3 | 49.7 |
| HellaSwag | 68.1 | 67.9 | 68.2 | 68.4 | 68.6 | 66.9 | 68.2 | 68.5 | 68.6 |
| NQ | 17.5 | 17.6 | 18.1 | 18.2 | 18.7 | 18.8 | 17.9 | 18.2 | 18.4 |
| TriviaQA | 48.7 | 48.7 | 49.2 | 49.6 | 49.8 | 50.5 | 48.8 | 49.3 | 49.8 |
| SFT CE | 0.880 | 0.881 | 0.881 | 0.882 | 0.887 | 0.896 | 0.881 | 0.882 | 0.888 |
| C4 CE | 2.929 | 2.935 | 2.925 | 2.912 | 2.882 | 2.927 | 2.939 | 2.936 | 2.894 |

**At 50% of training.**

|  | SFT | fixed, c 0.03 | fixed, c 0.1 | fixed, c 0.3 | fixed, c 1 | fixed, c 3 | dynamic, ratio 0.003 | dynamic, ratio 0.01 | dynamic, ratio 0.03 |
|---|---|---|---|---|---|---|---|---|---|
| **learning** | 46.3 | 44.7 | 45.3 | 44.2 | 42.3 | 38.6 | 45.2 | 44.0 | 41.8 |
| GSM8K | 45.3 | 46.2 | 46.4 | 44.7 | 43.4 | 44.4 | 45.0 | 43.7 | 44.3 |
| IFEval | 47.3 | 43.3 | 44.2 | 43.8 | 41.2 | 32.9 | 45.5 | 44.2 | 39.4 |
| **retention** | 43.6 | 43.8 | 44.0 | 44.2 | 44.4 | 45.0 | 43.6 | 44.1 | 44.5 |
| MMLU | 43.5 | 43.3 | 43.3 | 43.4 | 43.3 | 44.2 | 42.7 | 43.3 | 43.7 |
| ARC-C | 48.5 | 49.3 | 49.4 | 49.1 | 48.7 | 49.3 | 49.0 | 49.1 | 49.1 |
| HellaSwag | 65.1 | 65.1 | 65.3 | 65.9 | 66.9 | 67.5 | 65.3 | 65.6 | 66.7 |
| NQ | 17.2 | 17.5 | 17.9 | 18.6 | 18.8 | 18.8 | 17.6 | 18.3 | 18.5 |
| TriviaQA | 48.5 | 48.7 | 49.1 | 49.4 | 49.9 | 50.8 | 48.5 | 49.2 | 50.0 |
| SFT CE | 0.894 | 0.894 | 0.895 | 0.897 | 0.901 | 0.911 | 0.894 | 0.896 | 0.902 |
| C4 CE | 2.906 | 2.911 | 2.906 | 2.893 | 2.864 | 2.858 | 2.914 | 2.903 | 2.871 |

**At 25% of training.**

|  | SFT | fixed, c 0.03 | fixed, c 0.1 | fixed, c 0.3 | fixed, c 1 | fixed, c 3 | dynamic, ratio 0.003 | dynamic, ratio 0.01 | dynamic, ratio 0.03 |
|---|---|---|---|---|---|---|---|---|---|
| **learning** | 43.3 | 42.3 | 41.6 | 41.4 | 39.5 | 36.6 | 42.7 | 39.9 | 37.7 |
| GSM8K | 42.9 | 43.1 | 43.5 | 43.5 | 41.4 | 41.4 | 43.2 | 41.7 | 40.3 |
| IFEval | 43.6 | 41.4 | 39.7 | 39.4 | 37.5 | 31.8 | 42.1 | 38.1 | 35.1 |
| **retention** | 43.1 | 43.5 | 43.2 | 43.9 | 44.2 | 44.5 | 43.2 | 43.9 | 44.6 |
| MMLU | 42.2 | 42.4 | 41.9 | 41.9 | 42.5 | 43.2 | 41.6 | 42.3 | 42.8 |
| ARC-C | 47.3 | 48.3 | 47.5 | 49.3 | 49.2 | 49.9 | 48.4 | 49.0 | 50.3 |
| HellaSwag | 65.5 | 65.8 | 66.1 | 66.3 | 66.7 | 66.3 | 65.8 | 66.1 | 66.7 |
| NQ | 17.3 | 17.4 | 17.5 | 17.9 | 18.5 | 18.4 | 17.1 | 18.1 | 18.6 |
| TriviaQA | 49.6 | 49.8 | 49.8 | 50.3 | 50.6 | 51.1 | 49.8 | 49.7 | 50.2 |
| SFT CE | 0.938 | 0.939 | 0.939 | 0.941 | 0.944 | 0.952 | 0.939 | 0.940 | 0.945 |
| C4 CE | 2.936 | 2.920 | 2.911 | 2.888 | 2.865 | 2.889 | 2.921 | 2.897 | 2.873 |

**HellaSwag along training** (dip = base − the lowest export scored so far; base 69.0).

| run | 25% | 50% | 75% | 100% | dip |
|---|---|---|---|---|---|
| SFT | 65.5 | 65.1 | 68.1 | 68.3 | 3.9 |
| fixed, c 0.03 | 65.8 | 65.1 | 67.9 | 68.2 | 3.9 |
| fixed, c 0.1 | 66.1 | 65.3 | 68.2 | 68.3 | 3.6 |
| fixed, c 0.3 | 66.3 | 65.9 | 68.4 | 68.4 | 3.1 |
| fixed, c 1 | 66.7 | 66.9 | 68.6 | 68.5 | 2.3 |
| fixed, c 3 | 66.3 | 67.5 | 66.9 | 68.0 | 2.7 |
| dynamic, ratio 0.003 | 65.8 | 65.3 | 68.2 | 68.4 | 3.7 |
| dynamic, ratio 0.01 | 66.1 | 65.6 | 68.5 | 68.4 | 3.4 |
| dynamic, ratio 0.03 | 66.7 | 66.7 | 68.6 | 68.5 | 2.3 |

## 4. Stage IV: the pre-registered comparison at matched learning

Each arm at the setting the pre-registered rule takes from its stage III curve (the run with the highest retention on the tuning tasks among those that learn at least L* − 0.5 = 49.9): sft at lr 2e-05; cka at lr 3e-05, c 0.03; cka_mid at lr 3e-05, c 0.03; mse at lr 3e-05, c 0.03. Seed 0 is that curve run; seeds 1 and 2 were added on 2026-12-10. Primary outcome: held-out retention of the final models against SFT at the same seed; the learning rows show how well the match held.

| run | exports scored | held-out tasks scored | trained on |
|---|---|---|---|
| `main-sft-lr2e-05-s0` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-sft-lr2e-05-s1` | 25%, 50%, 75%, 100% | yes | r817u29n06.misha.ycrc.yale.edu |
| `main-sft-lr2e-05-s2` | 25%, 50%, 75%, 100% | yes | r817u35n05.misha.ycrc.yale.edu |
| `main-cka-lr3e-05-c0.03-s0` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-cka-lr3e-05-c0.03-s1` | 25%, 50%, 75%, 100% | yes | r4507u05n01.misha.ycrc.yale.edu |
| `main-cka-lr3e-05-c0.03-s2` | 25%, 50%, 75%, 100% | yes | r817u29n06.misha.ycrc.yale.edu |
| `main-cka_mid-lr3e-05-c0.03-s0` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-cka_mid-lr3e-05-c0.03-s1` | 25%, 50%, 75%, 100% | yes | r817u23n06.misha.ycrc.yale.edu, r817u15n06.misha.ycrc.yale.edu |
| `main-cka_mid-lr3e-05-c0.03-s2` | 25%, 50%, 75%, 100% | yes | r817u35n05.misha.ycrc.yale.edu |
| `main-mse-lr3e-05-c0.03-s0` | 25%, 50%, 75%, 100% | yes | not in this checkout |
| `main-mse-lr3e-05-c0.03-s1` | 25%, 50%, 75%, 100% | yes | r817u29n06.misha.ycrc.yale.edu |
| `main-mse-lr3e-05-c0.03-s2` | 25%, 50%, 75%, 100% | yes | r817u35n06.misha.ycrc.yale.edu |

**At 100% of training** (mean ± sd over the seeds scored, n in the header).

|  | sft (n=3) | cka (n=3) | cka_mid (n=3) | mse (n=3) |
|---|---|---|---|---|
| **learning** | 50.7 ± 0.3 | 50.3 ± 0.2 | 50.2 ± 0.5 | 50.6 ± 0.2 |
| GSM8K | 52.4 ± 1.2 | 52.1 ± 1.0 | 51.6 ± 0.4 | 53.0 ± 0.7 |
| IFEval | 48.9 ± 0.9 | 48.5 ± 1.3 | 48.7 ± 1.1 | 48.2 ± 0.7 |
| **retention** | 45.5 ± 0.0 | 45.1 ± 0.0 | 45.0 ± 0.2 | 45.0 ± 0.2 |
| MMLU | 43.9 ± 0.1 | 43.9 ± 0.0 | 43.9 ± 0.2 | 44.0 ± 0.3 |
| ARC-C | 51.1 ± 0.1 | 51.0 ± 0.2 | 50.5 ± 0.4 | 50.2 ± 0.4 |
| HellaSwag | 68.6 ± 0.1 | 68.1 ± 0.2 | 68.1 ± 0.1 | 68.0 ± 0.3 |
| NQ | 18.4 ± 0.2 | 17.5 ± 0.2 | 17.3 ± 0.2 | 18.0 ± 0.4 |
| TriviaQA | 50.3 ± 0.2 | 48.5 ± 0.3 | 48.5 ± 0.1 | 48.9 ± 0.2 |
| **held-out retention** | 34.2 ± 0.2 | 33.7 ± 0.3 | 33.7 ± 0.2 | 33.7 ± 0.3 |
| AGIEval-En | 36.2 ± 0.5 | 36.3 ± 0.7 | 36.4 ± 0.5 | 36.0 ± 0.9 |
| MMLU-Pro | 16.2 ± 0.1 | 16.3 ± 0.2 | 16.2 ± 0.2 | 16.3 ± 0.1 |
| SFT CE | 0.874 ± 0.001 | 0.867 ± 0.001 | 0.867 ± 0.001 | 0.867 ± 0.001 |
| C4 CE | 2.873 ± 0.000 | 2.933 ± 0.001 | 2.926 ± 0.000 | 2.925 ± 0.001 |

Each anchored arm against SFT at the same seed: mean difference, each seed's, and a 95% t interval over the seed pairs.

|  | score | seeds | difference | by seed | 95% interval |
|---|---|---|---|---|---|
| cka − sft | held-out retention | 0, 1, 2 | -0.6 | -0.4, -0.8, -0.4 | [-1.1, -0.0] |
| cka − sft | retention | 0, 1, 2 | -0.4 | -0.4, -0.4, -0.4 | [-0.4, -0.3] |
| cka − sft | learning | 0, 1, 2 | -0.4 | +0.1, -0.5, -0.7 | [-1.5, +0.7] |
| cka_mid − sft | held-out retention | 0, 1, 2 | -0.5 | -0.4, -0.7, -0.5 | [-1.0, -0.0] |
| cka_mid − sft | retention | 0, 1, 2 | -0.5 | -0.5, -0.4, -0.8 | [-1.1, +0.0] |
| cka_mid − sft | learning | 0, 1, 2 | -0.5 | -0.0, -0.2, -1.2 | [-2.0, +1.0] |
| mse − sft | held-out retention | 0, 1, 2 | -0.5 | -0.6, -0.6, -0.4 | [-0.8, -0.3] |
| mse − sft | retention | 0, 1, 2 | -0.5 | -0.3, -0.4, -0.6 | [-0.9, -0.0] |
| mse − sft | learning | 0, 1, 2 | -0.0 | +0.4, -0.3, -0.3 | [-1.1, +1.0] |

Within a seed, with a 95% paired bootstrap interval over instances (pairs whose predictions are both in this checkout):

|  | learning | retention | held-out retention |
|---|---|---|---|
| cka − sft, seed 1 | -0.5 [-2.6, +1.6] | -0.4 [-0.8, +0.1] | -0.8 [-1.3, -0.4] |
| cka − sft, seed 2 | -0.7 [-2.6, +1.2] | -0.4 [-0.8, -0.0] | -0.4 [-0.9, -0.0] |
| cka_mid − sft, seed 1 | -0.2 [-2.2, +1.8] | -0.4 [-0.8, +0.0] | -0.7 [-1.2, -0.3] |
| cka_mid − sft, seed 2 | -1.2 [-3.2, +0.8] | -0.8 [-1.2, -0.4] | -0.5 [-0.9, -0.1] |
| mse − sft, seed 1 | -0.3 [-2.3, +1.7] | -0.4 [-0.8, +0.0] | -0.6 [-1.0, -0.1] |
| mse − sft, seed 2 | -0.3 [-2.3, +1.7] | -0.6 [-1.1, -0.2] | -0.4 [-0.8, +0.0] |

