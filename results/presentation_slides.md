# Presentation: content for slides 2–5

Numbers as of 2026-12-01: SFT and CKA curves complete, CKA-mid 4 of 7 runs, MSE still training
(see `results/experiments/main/report.md`).

---

## Slide 2 — Introduction and motivation

**Title:** Can anchoring a model's internal representations reduce forgetting during post-training?

- **Problem:** fine-tuning a pretrained LLM to follow instructions (supervised fine-tuning, SFT) teaches new skills but erodes some of what it learned in pretraining. This is often called forgetting or the "alignment tax."
- **Idea:** during SFT, add a loss that keeps the model's internal representations close to those of the frozen base model.
- **The tool, CKA (Centered Kernel Alignment):** it compares the *geometry* of two sets of hidden states (how examples relate to each other), not the raw vectors. That leaves the model free to change its features as long as their relational structure stays the same.
- **Prior work:**
  - CKA as a similarity measure between networks (Kornblith et al., 2019).
  - CKA as a distillation loss (Jung et al., 2023; RCKA, IJCAI 2024) and in LLM fine-tuning (TRepLiNa, 2025).
  - CKA-based quantization-aware distillation recovers accuracy by matching a teacher's layerwise geometry (Tu et al., 2026).
  - DINOv3's Gram anchoring: matching Gram matrices to an earlier model prevents dense features from degrading over long training.
- **Gap:** CKA hasn't been tested as a regularizer during LLM post-training across many layers, or against simpler anchors on a fair, compute-matched basis.
- **Our question:** does a CKA anchor retain more general capability than plain SFT and simpler anchors, at the same amount of learning?

*Visual:* a diagram of the student model being trained on SFT data, with a frozen base model beside it and a CKA loss between their hidden layers.

---

## Slide 3 — Methods and approach

**Setup**
- **Model:** OLMo-2-0425-1B, the fully open base checkpoint, so base weights, data and recipe are all public.
- **Data and recipe:** the full OLMo 2 Tülu 3 SFT mixture (about 860k conversations) with Ai2's 1B SFT recipe: 2 epochs, 13,434 steps, batch 128.

**Arms compared**
- **SFT:** cross-entropy only.
- **SFT + CKA:** anchored to the frozen base model at all 16 layers, with loss = CE + λ·mean over layers of (1 − CKA).
- **SFT + CKA-mid:** the same anchor on the middle layers only.
- **SFT + MSE:** hidden-state matching to the base model, as a simpler anchor.

**Making it fair**
- **Anchor strength is calibrated per arm:** λ is set so the anchor's gradient is on the same scale as the CE gradient, then swept over c ∈ {0.03, 0.1, 0.3, 1, 3} × that scale.
- **Controls:**
  - same data, data order, steps, seeds, precision and hardware (one H200 per run);
  - each arm gets the same tuning budget of 7 runs.

**Evaluation**
- **Tool:** OLMES, Ai2's own evaluation suite. We first reproduced Ai2's published OLMo 2 1B numbers: 42 of 44 within ±1 point.
- **Learning:** the mean of IFEval and GSM8K.
- **Retention:** the mean of MMLU, ARC-C, HellaSwag and Natural Questions. These are used for tuning.
- **Held-out retention:** the mean of TriviaQA, AGIEval and MMLU-Pro. These are never used for any choice.

**Key design decision:** lowering SFT's learning rate also trades learning for retention, so comparing arms at one learning rate is confounded. Instead we compare learning-vs-retention curves: at the same learning, which arm retains more?

*Visual:* the four arms in a row, plus a small timeline of the stages: noise floor (3 seeds) → learning-rate sensitivity → curves (7 runs per arm) → final comparison (3 seeds at matched learning).

---

## Slide 4 — Current results

**Headline:** CKA keeps the model's representations very close to the base model, but so far that doesn't buy more benchmark retention than simply lowering SFT's learning rate.

**Same learning rate (3e-5, 3 seeds each)**

| | Learning | Retention | Held-out retention | Similarity to base (CKA) |
|---|---|---|---|---|
| Base model | 27.1 | 46.7 | 35.4 | 1.000 |
| SFT | 50.7 | 45.2 | 33.5 | 0.959 |
| SFT + CKA (c = 0.3) | 48.0 | 45.2 | 33.7 | 0.992 |

**Same learning, from the curves (one seed each)**

| | Learning | Retention | Held-out retention |
|---|---|---|---|
| SFT, lr 1e-5 | 48.6 | 45.8 | 34.8 |
| CKA, best run at this learning (lr 1.5e-5) | 48.3 | 45.8 | 34.6 |
| CKA-mid, lr 1.5e-5 | 47.6 | 45.7 | 34.4 |

**Findings**
1. **CKA costs learning, mostly instruction following:** IFEval is 4.9 points lower than SFT at the same learning rate.
2. **A stronger anchor doesn't buy retention:**
   - from c = 0.03 to c = 3, learning falls from 50.5 to 42.7;
   - retention stays flat (45.2 → 45.3);
   - representation similarity rises from 0.984 to 0.998.
3. **Matched learning:** CKA and CKA-mid curves lie on or slightly below SFT's curve. So far no anchor beats "SFT with a lower learning rate."
4. **Where forgetting happens:** mostly in factual recall.
   - TriviaQA drops from 54.6 to 48.2, and Natural Questions from 22.0 to 17.7.
   - MMLU, ARC and HellaSwag barely move.
   - CKA recovers about 1 TriviaQA point at the same learning rate, but a lower SFT learning rate recovers more.
5. **Noise:** across seeds, learning varies by up to 0.5 points and retention by up to 0.2, so differences smaller than about 0.5 aren't meaningful.

*Visual:* `results/experiments/main/plots/curves.png`, a learning vs retention scatter with one curve per arm. Add the base model as a reference line.

*Caveat on the slide:* curve runs use one seed each; MSE and the final 3-seed comparison are still running.

---

## Slide 5 — Conclusion, discussion and future work

**Takeaways so far**
- Anchoring representations with CKA works mechanically: the model stays much closer to the base in representation space.
- But representation similarity is not the same as retained capability. It doesn't translate into better benchmark retention.
- Once you compare at matched learning, lowering the learning rate is an equally good (and free) way to forget less.
- **Methodological lesson:** compare methods by their learning-retention curves, not at a single learning rate. A single-point comparison would have made CKA look like a pure trade-off rather than "no better than a lower learning rate."

**Limitations**
- One model (1B) and one SFT dataset.
- Forgetting here is small: about 1.5 points of retention. That leaves little headroom for any regularizer.
- Curve runs use one seed each.

**Next steps**
- Finish the MSE curve, then the final comparison: each arm's best setting at matched learning, 3 seeds, judged on held-out retention.
- A moving anchor (CKA to an exponential-moving-average teacher) and the remaining baselines from the proposal (KL, LoRA).
- Settings with more forgetting, where anchoring has room to help: longer or later post-training stages (DPO, RL), larger learning rates, larger models.
- Target what is actually lost: knowledge recall (TriviaQA, NQ). Analyse which layers drift and anchor only those.
