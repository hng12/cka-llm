# Sweep `lam`: learning vs retention (Measured)

Spec: `configs/sweeps/lambda.yaml`. Every number is from our runs, scored on every instance. Values are means over seeds (± sd when there are several); parentheses give the difference from plain SFT.

- **Retention**: mean of 18 base-suite tasks (pre-registered; excludes GSM8K and BBH, which the SFT data teaches).
- **Knowledge**: mean of naturalqs::olmes, triviaqa::olmes, jeopardy::olmes.
- **Val CE**: cross-entropy on 2k held-out SFT conversations (assistant tokens); lower = learned more.
- **Drift**: mean per-layer linear CKA to the base model on held-out SFT data (1 = unchanged).
- **c**: relative weight (lambda / unit weight; same strength across methods); λ: the loss weight.

| method | c | λ | seeds | Val CE | ifeval::tulu | gsm8k::tulu | Retention | Knowledge | Drift |
|---|---|---|---|---|---|---|---|---|---|
| base model | – | – | – | – | – | – | 56.2 | 47.0 | 1 |
| sft | – | – | 0 | – | – | – | – | – | – |
| cka | 0.03 | 0.29 | 0 | – | – | – | – | – | – |
| cka | 0.1 | 0.96 | 0 | – | – | – | – | – | – |
| cka | 0.3 | 2.9 | 0 | – | – | – | – | – | – |
| cka | 1 | 9.6 | 0 | – | – | – | – | – | – |
| cka | 3 | 29 | 0 | – | – | – | – | – | – |
| cka | 10 | 96 | 0 | – | – | – | – | – | – |
| cka_mid | 0.03 | 0.26 | 0 | – | – | – | – | – | – |
| cka_mid | 0.1 | 0.88 | 0 | – | – | – | – | – | – |
| cka_mid | 0.3 | 2.6 | 0 | – | – | – | – | – | – |
| cka_mid | 1 | 8.8 | 0 | – | – | – | – | – | – |
| cka_mid | 3 | 26 | 0 | – | – | – | – | – | – |
| cka_mid | 10 | 88 | 0 | – | – | – | – | – | – |
| mse | 0.03 | 0.061 | 0 | – | – | – | – | – | – |
| mse | 0.1 | 0.2 | 0 | – | – | – | – | – | – |
| mse | 0.3 | 0.61 | 0 | – | – | – | – | – | – |
| mse | 1 | 2 | 0 | – | – | – | – | – | – |
| mse | 3 | 6.1 | 0 | – | – | – | – | – | – |
| mse | 10 | 20 | 0 | – | – | – | – | – | – |

0/19 runs finished training.
