# DL Lesson 4: Loss Functions

Cross-entropy for language models (shifted targets, perplexity = e^loss, `ignore_index`) is already in `ngram-lm.md` section 4b. This lesson is the general picture: which loss for which task, and why.

## 1. What a loss is

A single number that says how wrong the model is on a batch. Training = minimize it with gradients (Lesson 2), so it must be **differentiable** and its gradient should be **informative** (large when the model is badly wrong).

Loss vs metric: we **train** on a smooth loss (cross-entropy) but **report** a metric (accuracy, F1, BLEU, perplexity). Metrics are often not differentiable.

## 2. The big idea: most losses are maximum likelihood

Pick a probability model for the target, then minimize **−log P(target | input)**:

| Assume the target is… | −log likelihood becomes |
|---|---|
| Gaussian around the prediction | **MSE** |
| Laplace around the prediction | **MAE** |
| Bernoulli (yes/no) | **binary cross-entropy** |
| Categorical (one of K) | **cross-entropy** |

So "why MSE for regression and CE for classification?" → **each is the MLE for the right noise model.**

### Doubt: maximum likelihood, slowly

(Short version also in `lm-tokenization-unigram.md`, "Likelihood and MLE".)

**The idea in one line:** pick the parameters under which the data you actually saw would have been **most probable**.

**Probability vs likelihood:**
- Probability: parameters fixed, ask about data. "If the coin is fair, how likely are 7 heads in 10?"
- Likelihood: data fixed, ask about parameters. "I saw 7 heads in 10. How plausible is θ = 0.5? θ = 0.7?"
Same formula P(data | θ), read in the other direction. L(θ) is **not** a probability distribution over θ (it doesn't sum to 1).

**Coin example:** 10 flips, 7 heads, 3 tails, flips independent. L(θ) = θ⁷ (1 − θ)³ (verified in Python):
| θ | 0.3 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 |
|---|---|---|---|---|---|---|
| L(θ) | 0.00008 | 0.00098 | 0.00179 | **0.00222** | 0.00168 | 0.00048 |
| log L | −9.50 | −6.93 | −6.32 | **−6.11** | −6.39 | −7.65 |

Peak at θ = 0.7. Calculus: log L = 7 log θ + 3 log(1 − θ); derivative 7/θ − 3/(1 − θ) = 0 → **θ = 7/10**. MLE = "count / total", the same as n-gram counting.

**Why take the log:**
1. Products become sums (easy to differentiate, one term per example, which fits mini-batch SGD).
2. Avoids underflow: a product of millions of probabilities < 1 is 0 in floating point.
3. log is increasing, so the maximum is in the same place.
We **minimize the negative log-likelihood (NLL)** because optimizers minimize.

**From MLE to the usual losses:**
- **Bernoulli → BCE.** P(y | p) = p^y (1 − p)^(1−y). −log = −[y log p + (1 − y) log(1 − p)]. That's BCE.
- **Categorical → CE.** P(y = k) = p_k. −log = −log p_correct. That's cross-entropy.
- **Gaussian → MSE.** y ~ N(ŷ, σ²): −log P = (y − ŷ)²/(2σ²) + constant. Minimizing it = minimizing squared error.

**In a neural network** the "parameters" θ are all the weights, and the network outputs the distribution (p = σ(z), softmax over the vocab, or the mean ŷ). Training with CE/MSE by gradient descent **is** maximum likelihood; there's just no closed form like 7/10, so we climb the log-likelihood step by step.

**For an LM:** P(text) = ∏ P(token_t | tokens before t) (chain rule, no independence assumption). NLL = Σ −log P(token_t | context) = the summed cross-entropy. My val CE 3.754 is the average NLL per token; PPL = e^3.754 = 42.67.

**Weaknesses and the fix:**
- With little data MLE overfits: 3 flips, 3 heads → θ = 1.0, "tails is impossible". Same as zero counts in n-grams.
- **MAP** (maximum a posteriori) adds a prior: maximize log P(data | θ) + log P(θ). A Gaussian prior on the weights gives an extra −λ‖w‖² term, which is exactly **L2 regularization / weight decay** (Lesson 8). Add-one smoothing is MAP with a uniform-ish prior.

**Interview line:** "MLE picks the parameters that make the observed data most probable. We minimize the negative log-likelihood; for a categorical output that's cross-entropy, for a Bernoulli output it's BCE, and under Gaussian noise it's MSE. Adding a prior gives MAP, which is where weight decay comes from."

## 3. Regression losses (verified in PyTorch)

Targets y = (3, 5, 2, 7), predictions ŷ = (2.5, 5, 3, 17). The last one is an **outlier** error of 10.

| Loss | Formula | Value | Without the outlier |
|---|---|---|---|
| MSE (L2) | mean (ŷ − y)² | **25.31** | 0.42 |
| MAE (L1) | mean \|ŷ − y\| | **2.875** | 0.50 |
| Huber (δ = 1) | ½e² if \|e\| ≤ δ, else δ(\|e\| − ½δ) | **2.53** | |

- **MSE** squares errors: the one outlier contributes 100 of 101.25. Gradient 2(ŷ − y) grows with the error. Sensitive to outliers; predicts the **mean**.
- **MAE**: gradient is ±1 whatever the size, so robust to outliers, but not smooth at 0. Predicts the **median**.
- **Huber / smooth L1**: MSE for small errors, MAE for large ones. Used in object-detection box regression and in RL (DQN).

## 4. Binary cross-entropy (BCE)

For y ∈ {0, 1} and predicted p = σ(z):
**BCE = −[y·log p + (1 − y)·log(1 − p)]**

If y = 1, loss = −log p:
| p | 0.9 | 0.6 | 0.1 | 0.01 |
|---|---|---|---|---|
| loss | 0.105 | 0.511 | 2.303 | 4.605 |

Confidently wrong is punished **hard** (and goes to ∞ as p → 0).

Gradient w.r.t. the logit: **∂L/∂z = p − y** (Lesson 2).

Multi-label (an example can have several labels): one sigmoid + BCE per label. In PyTorch use `BCEWithLogitsLoss` (takes logits, stable).

## 5. Why not MSE for classification? (a classic question)

Put MSE on a sigmoid output, y = 1: L = (p − 1)², gradient w.r.t. z = 2(p − 1)·**p(1 − p)**.

| p (model's prob for the true class) | BCE gradient (p − y) | MSE gradient |
|---|---|---|
| 0.5 (unsure) | −0.50 | −0.25 |
| **0.01 (confidently wrong)** | **−0.99** | **−0.0196** |

With MSE, the extra σ' = p(1 − p) factor makes the gradient **vanish exactly when the model is most wrong**. BCE's log cancels it, so the gradient stays large. Also: BCE is convex in the logit for logistic regression, MSE + sigmoid isn't.

## 6. Multi-class cross-entropy

**CE = −log p_correct**, with p = softmax(logits). Gradient = p − y (one-hot). Worked example and LM usage: `ngram-lm.md` 4b.

Useful facts:
- **Starting loss sanity check**: a fresh model should be roughly uniform, so loss ≈ **ln(K)**. For my vocab: ln(12,000) = **9.39** (Telugu), ln(10,000) = **9.21** (Nepali). If step-0 loss is far above that, init is wrong (default PyTorch init + tied weights does this; tested with `code/mini_gpt.py`).
- **`ignore_index`** drops positions from the loss (padding, SFT prompt tokens = −1).
- **reduction='mean'** averages over positions; with `sum`, the effective LR scales with batch size.

## 7. Label smoothing

Replace the one-hot target with (1 − ε) on the correct class and ε spread uniformly over all K classes.

Example (logits [2, 0.5, 1, 0.1], correct = class 0): plain CE = **0.554**; with ε = 0.1 → **0.664**. The loss is higher because the model is now also penalized for being *too* confident.

- Stops logits growing without bound, improves **calibration**, mild regularizer.
- Standard in image classification and the original Transformer for translation (ε = 0.1).
- Usually **not** used for LM pretraining: it distorts the probabilities and so perplexity. My code doesn't use it.

### Doubt: label smoothing, how it's done and whether LMs use it

**Idea:** label smoothing prevents the model from becoming overconfident. Instead of teaching it "correct class = 100%, all others = 0%", we teach it "correct class = 90%, others share 10%". It discourages extreme confidence and can improve calibration and generalization. In short: **don't just make the model correct; make its confidence more reasonable.**

**How:** change the **target labels** before calculating cross-entropy. The model architecture stays exactly the same; we don't change the model's predictions, only the targets used in the loss.

4 classes, correct class = class 1, ε = 0.1:
1. Normal target: [1, 0, 0, 0]
2. Smoothed target: [0.9, 0.0333, 0.0333, 0.0333]
3. Cross-entropy with the new target: **L = −Σᵢ yᵢ log pᵢ** (now every class's log-prob contributes, not just the correct one)

PyTorch:
```python
import torch.nn.functional as F
loss = F.cross_entropy(logits, targets, label_smoothing=0.1)
```
PyTorch handles the smoothing internally.

⚠️ **Exact detail:** PyTorch's formula spreads ε over **all K classes, including the correct one**: target = (1 − ε)·one_hot + ε/K. For K = 4, ε = 0.1 that's **[0.925, 0.025, 0.025, 0.025]**, not [0.9, 0.033, 0.033, 0.033] (that second version puts ε only on the wrong classes; both exist in papers). On logits [2, 0.5, 1, 0.1] (verified): plain CE 0.554, PyTorch smoothing **0.664**, the "ε on others only" version **0.701**.

**Do transformer LMs use it?** Usually **no**, not in standard decoder-only pretraining.
- Original Transformer (2017): used label smoothing (ε = 0.1) for machine translation. It hurt perplexity but improved BLEU.
- GPT-style LM pretraining: ordinary next-token cross-entropy with one-hot targets, no label smoothing.
- Why: label smoothing changes the target distribution and distorts the standard perplexity / likelihood objective; with huge data, overconfidence is less of a problem.
- **My Telugu and Nepali LMs used ordinary cross-entropy, no label smoothing** (`F.cross_entropy(..., ignore_index=-1)`).

## 8. Imbalanced classes

- **Class weights**: multiply each class's loss by e.g. 1/frequency (`weight=` in `CrossEntropyLoss`).
- **Focal loss** (RetinaNet): FL = −(1 − p)^γ log p, γ ≈ 2. Down-weights easy examples.
  - Easy, p = 0.9: CE 0.105 → focal **0.001** (100× smaller)
  - Hard, p = 0.1: CE 2.303 → focal **1.87** (barely changed)
  - So training focuses on the hard, rare cases.
- Or resample (oversample the rare class).

## 9. KL divergence

Measures how different distribution Q is from P:
**KL(P ‖ Q) = Σ P(x) log(P(x) / Q(x))**, ≥ 0, = 0 only if P = Q. **Not symmetric.**

Example: P = (0.7, 0.2, 0.1), Q = (0.5, 0.3, 0.2): KL(P‖Q) = **0.085**, KL(Q‖P) = **0.092**.

Link to cross-entropy: **H(P, Q) = H(P) + KL(P ‖ Q)**. Here 0.887 = 0.802 + 0.085. With fixed data P, minimizing cross-entropy = minimizing KL to the data.

Where it shows up:
- **Knowledge distillation**: student matches the teacher's softened distribution (softmax with temperature T, Lesson 3) via KL.
- **RLHF / PPO**: a KL penalty keeps the fine-tuned model close to the SFT model. DPO has the same idea built in.
- **VAEs**: KL between the encoder's distribution and a N(0, 1) prior.

## 10. Other losses to recognize

| Loss | Use |
|---|---|
| Hinge: max(0, 1 − y·z), y ∈ {−1, +1} | SVMs; margin-based |
| Contrastive / InfoNCE: CE where the "classes" are the other items in the batch | CLIP, SimCLR, sentence embeddings |
| Triplet: max(0, d(a, p) − d(a, n) + margin) | face recognition, retrieval |
| CTC | speech recognition (unaligned sequences) |
| DPO loss: −log σ(β·[margin of chosen vs rejected, relative to the reference model]) | preference tuning of LLMs |

## 11. Connection to my project

- **Pretraining loss** = token-level cross-entropy over 12K (Telugu) / 10K (Nepali) classes, `F.cross_entropy(..., ignore_index=-1)`. Final val CE: **3.754** Telugu, **3.428** Nepali (nats/token) → PPL 42.67 / 30.83.
- Starting loss should be ≈ 9.39 / 9.21 (= ln V). From 9.39 down to 3.75 means the model went from "uniform over 12K tokens" to "as uncertain as choosing among ~43 tokens".
- **SFT loss** = the same CE, but prompt targets set to −1 so only the answer + EOS count. Best val loss 0.485 (Telugu) / 0.536 (Nepali).
- The transitive_relation task is effectively a **binary** classification (more / less) solved with a 12K-way softmax; Telugu's 32% on a 50%-chance task suggests the model is biased toward one token. Class balance in the SFT data is the first thing to check.
- If asked about next steps: preference tuning (DPO) uses a KL-anchored loss on top of this SFT model.

## 12. Likely interview questions

1. **Why MSE for regression and cross-entropy for classification?** Each is maximum likelihood for its noise model (Gaussian vs categorical).
2. **Why not MSE with sigmoid/softmax?** Gradient gets multiplied by σ', which vanishes when the model is confidently wrong.
3. **MSE vs MAE?** MSE punishes outliers heavily (mean); MAE is robust (median). Huber combines them.
4. **BCE vs CE?** BCE: one or more independent yes/no labels (sigmoid). CE: exactly one of K classes (softmax).
5. **What does label smoothing do?** Softens targets; prevents over-confidence, improves calibration.
6. **How do you handle class imbalance?** Class weights, focal loss, resampling; report F1 / PR-AUC, not accuracy.
7. **What's KL divergence and how is it related to cross-entropy?** H(P,Q) = H(P) + KL(P‖Q); asymmetric; used in distillation and RLHF.
8. **What loss should a freshly initialized K-class classifier have?** ln K.
9. **Why use `BCEWithLogitsLoss` / `cross_entropy` on logits instead of probabilities?** Fuses log and sigmoid/softmax with the log-sum-exp trick for numerical stability.

## 13. Self-check

1. Predictions (1, 2) vs targets (0, 4): MSE and MAE? (MSE (1 + 4)/2 = 2.5; MAE (1 + 2)/2 = 1.5)
2. BCE when y = 0 and p = 0.9? (−ln 0.1 = 2.303)
3. A fresh 10-class classifier starts at loss 15. What's wrong? (Should be ln 10 ≈ 2.30; logits too large, bad init)
4. Is KL(P‖Q) = KL(Q‖P)? (No)
5. Focal loss with γ = 0 equals what? (plain cross-entropy)
