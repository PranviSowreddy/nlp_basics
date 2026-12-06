# DL Lesson 8: Regularization (overfitting, weight decay, dropout, early stopping)

## 1. Overfitting and underfitting

The goal is to do well on **new** data, not the training data. Three splits:
- **Train**: fit the weights.
- **Validation**: choose hyperparameters and checkpoints, decide when to stop.
- **Test**: touched once at the end, for the honest final number.

| | Train error | Val error | Meaning |
|---|---|---|---|
| Underfitting (high bias) | high | high | model too simple / not trained enough |
| Good fit | low | low, close to train | |
| Overfitting (high variance) | **very low** | **much higher** | memorizing noise and specifics |

### Worked example (verified in Python)
Fit 10 noisy points from sin(2πx) (noise std 0.3) with polynomials; test error measured against the true curve:

| Model | Train MSE | Test MSE | |
|---|---|---|---|
| Degree 1 (line) | 0.467 | 0.213 | underfits: too simple |
| Degree 3 | 0.055 | **0.029** | good |
| Degree 9 | **0.000** | 0.751 | overfits: passes through every point, wild in between |
| Degree 9 + L2 penalty (λ = 0.001) | 0.085 | **0.024** | same model, regularized: as good as degree 3 |

Degree 9 has 10 parameters for 10 points, so it can fit the noise exactly. **Regularization = keep the big model but stop it from using its capacity to memorize.**

### Bias-variance trade-off
Expected test error = **bias²** (error from wrong assumptions, too simple) + **variance** (sensitivity to the particular training sample, too flexible) + irreducible noise. Classic picture: as capacity grows, bias falls and variance rises; the best model sits in between.

**Modern twist, double descent**: very over-parameterized networks (far more params than examples) often generalize **better** again once past the point where they can fit the training data exactly. Big nets + regularization + SGD's implicit bias toward simple solutions. Worth naming in interviews.

### Summary to remember: bias–variance and double descent

- **Bias:** model too simple → underfitting.
- **Variance:** model too sensitive to the training data → overfitting.
- **Noise:** random error that cannot be eliminated.

**Test error ≈ Bias² + Variance + Noise**

**Double descent.** Traditional view: increasing model complexity eventually causes overfitting. Modern observation:
- Small model → underfits.
- Medium model → test error decreases, then increases.
- Very large model → test error can decrease again.

Key takeaway: bigger neural networks can sometimes generalize better, even after perfectly fitting the training data.

## 2. How to diagnose (learning curves)

Plot train and val loss over training:
- Both high and flat → underfitting: bigger model, train longer, higher LR, fewer constraints.
- Train keeps falling, val turns **up** → overfitting: more data, regularize, stop earlier.
- Val far below train → check for leakage, or dropout making train loss look worse.

## 3. L2 regularization / weight decay

Add a penalty on large weights: **L_total = L + (λ/2)·‖w‖²**. Gradient adds λw, so each step shrinks every weight a little: w ← w − η(g + λw) = (1 − ηλ)·w − ηg. Hence the name "weight **decay**".

Why it helps:
- Large weights let the model make sharp, extreme functions (the wild degree-9 curve has coefficients in the thousands); small weights make smoother functions.
- **Bayesian view**: L2 = a Gaussian prior on the weights; training becomes MAP instead of MLE (Lesson 4 MLE doubt).
- With Adam, use **AdamW** (decoupled decay), and skip biases and norm parameters (Lesson 5).

**L1 regularization**: penalty λ·Σ|w|. Gradient is λ·sign(w), a constant push toward 0, which drives many weights to **exactly 0** → sparse models / feature selection (Lasso). L2 shrinks all weights but rarely to exactly 0. L1 is rare in deep nets.

### Summary to remember: L2 regularization = MAP with a Gaussian prior

**1. What is MLE?** Training data D, model weights w. MLE asks: *which weights make the observed training data most likely?*
**w_MLE = argmax_w P(D | w)**
MLE might choose w = [100, −200, 300] if those maximize the likelihood. It only cares about fitting the observed data; it doesn't discourage large weights.

**2. What is MAP?** Maximum a posteriori asks: *which weights explain the data well AND were plausible before seeing the data?*
Bayes' theorem: **P(w | D) = P(D | w) · P(w) / P(D)**
- P(w | D): posterior, probability of the weights after seeing the data
- P(D | w): likelihood, how well the weights explain the data
- P(w): prior, which weights we believed plausible before seeing data
- P(D): evidence, a normalization constant
P(D) doesn't depend on w, so: **w_MAP = argmax_w P(D | w) · P(w)**. MAP considers both likelihood and prior.

**3. Where L2 comes in.** Choose a Gaussian prior w ~ N(0, σ²): we expect weights around zero; small weights are more probable, very large ones less probable.
Density: P(w) ∝ exp(−w² / 2σ²). For independent weights: **P(w) ∝ exp(−Σᵢ wᵢ² / 2σ²)**. Notice the squared weights.

**4. Turn MAP into a loss.** Maximize P(D | w)·P(w) → take the negative log → minimize
−log P(D | w) − log P(w) = −log P(D | w) + (1/2σ²)·Σᵢ wᵢ²
The negative log-likelihood is the data loss, so: **L_total = L_data + (1/2σ²)·Σᵢ wᵢ²**
Compare with L2 regularization: L_total = L_data + (λ/2)·Σᵢ wᵢ². Therefore **λ = 1/σ²**.

(Fine print: this holds when L_data is the **summed** NLL over the dataset. Training code usually averages the loss over N examples, so the equivalent is λ = 1/(N·σ²). Same idea: a tighter prior (small σ) means stronger regularization.)

**5. Intuition.** Two models fit the training data equally well:
| Model | Training loss | Weights |
|---|---|---|
| A | 0.1 | [2, 3] |
| B | 0.1 | [200, 300] |
Without regularization they're equally good. With a zero-centred Gaussian prior, A gets a small penalty (Σw² = 13), B a huge one (Σw² = 130,000). MAP prefers A.

In simple words:
- **MLE:** choose weights that explain the training data best.
- **MAP:** choose weights that explain the training data well while respecting our prior belief.
- **L2:** implements the belief that weights should be close to zero, via a Gaussian prior.

**Interview takeaway:** L2 regularization is equivalent to MAP estimation under a zero-mean Gaussian prior on the weights. The regularization strength λ is the inverse of the prior variance. (Bonus: L1 = MAP with a Laplace prior, which is why it gives sparse weights.)

## 4. Dropout (Srivastava, Hinton et al., 2014)

**During training, randomly set each activation to 0 with probability p**, a fresh random mask every forward pass.

### Inverted dropout (what PyTorch does)
Kept activations are multiplied by **1/(1 − p)** during training, so the **expected value is unchanged**. At inference: no dropout, no scaling, use all units.

Worked example (verified), x = (1, 2, …, 10), p = 0.5, training mode:
**(2, 4, 0, 8, 0, 0, 14, 16, 18, 0)**: about half are zeroed, the survivors are doubled. In eval mode: unchanged (1, 2, …, 10).
Check: mean of dropout(ones) with p = 0.1 over 1M values = 0.9997 ≈ 1.

(Old "non-inverted" dropout scaled at test time instead; same result, but inverted keeps inference code clean.)

### Why it works
- **Prevents co-adaptation**: no unit can rely on a specific other unit being there, so each must learn features useful on their own; representations become redundant and robust.
- **Implicit ensemble**: each mask is a different "thinned" sub-network (2ⁿ of them, sharing weights). Inference with all units and expected-value scaling approximates averaging them.
- Adds noise, like a data-augmentation on hidden features.

### Practical notes
- **`model.train()` vs `model.eval()`**: dropout (like BatchNorm, Lesson 7) behaves differently. Forgetting `eval()` gives noisy, worse predictions.
- Typical p: 0.1 in transformers, 0.5 in old fully connected layers, 0.2–0.3 on inputs/embeddings.
- Training loss looks higher with dropout on; compare train and val losses both in eval mode if you want a fair gap.
- Large LLMs trained for ~1 epoch on huge data often use **dropout = 0**: they underfit rather than overfit, and dropout just wastes capacity.
- Variants: **DropConnect** (drop weights), **attention dropout** (drop attention probabilities), **DropPath / stochastic depth** (drop whole residual blocks, used in vision transformers).

### Summary to remember: why can dropout hurt large LLM training?

1. **Less effective capacity:** randomly disabling activations makes it harder to learn complex patterns.
2. **Noisy training:** the model sees a slightly different network on every forward pass.
3. **Slower optimization:** it may need more training to reach the same performance.

If the model is already generalizing well (≈1 epoch over huge, deduplicated data, so it underfits rather than overfits), this extra regularization may not help, so many large LLMs set dropout = 0.

## 5. Early stopping

Track val loss during training, keep the checkpoint with the **lowest val loss**, stop when it hasn't improved for "patience" evaluations.
- Effective, free, and works with anything. Training longer increases effective capacity; stopping early limits it (roughly equivalent to L2 for simple models).
- Catch: you're using val to choose, so val is now slightly optimistic. That's why a separate test set exists.

## 6. Data-side regularization

**More data** is the best regularizer. When you can't get it, make it:
- **Images**: random crops, flips, rotations, colour jitter, Cutout, Mixup/CutMix.
- **Text**: back-translation, synonym replacement, random token deletion/masking, paraphrasing with an LLM. Harder than images because small edits can change meaning.
- **Synthetic data**: generated examples (my SFT reasoning set is fully template-generated).
- **Noise injection**: add noise to inputs or weights.

## 7. Other regularizers (seen in earlier lessons)

| Technique | Lesson |
|---|---|
| Label smoothing | L4 |
| BatchNorm (batch noise) | L7 |
| Small batch / SGD noise | L5 |
| Ensembles (train several models, average predictions) | - |
| Parameter sharing (weight tying, CNN filters) | L1/L9 |
| Smaller model / fewer epochs | - |

## 8. Connection to my project

- **Dropout 0.1** in four places (`transformer.py`, `config.py`): after embeddings (`emb_drop`), on attention weights (`attn_drop`) and on the attention output projection (`resid_drop`), and after GELU in the FFN.
- **Weight decay 0.1** (AdamW, matrices only) in both pretraining and SFT.
- **Pretraining is barely at risk of overfitting**: 500M tokens, ~1 epoch, 25.3M params (≈20 tokens/param). Each token is seen about once, so train and val loss stay close. Arguably dropout could be 0 here.
- **Deduplication is a regularization/evaluation issue too**: the Nepali leakage bug (manual and Sangraha corpora not deduplicated against each other) made val perplexity look better than it was (23.46 → 30.83 after the fix). Duplicates between train and val = measuring memorization, not generalization.
- **SFT is where overfitting shows**: 6,000 examples, 4 epochs.
  - Early stopping by val loss: `finetune.py` keeps `best.pt` when val loss improves. Telugu's best was at step 375 (end of epoch 1); after that val loss rose → overfitting.
  - **The val set shares the 24 training names**, so early stopping picked the checkpoint best at seen names, while the test uses 6 unseen names (val 43% vs test 7.5% for Telugu). A val set with held-out names would select for generalization. This is the "val must look like test" rule.
  - Ways to reduce it: fewer epochs, more name diversity, more templates, mixing in pretraining data, or LoRA (fewer trainable params).

## 9. Likely interview questions

1. **How do you detect overfitting?** Train loss keeps dropping while val loss rises; large train/val gap.
2. **Bias vs variance?** Bias: too simple, underfits. Variance: too flexible, overfits. Total error = bias² + variance + noise.
3. **How does L2 regularization work?** Penalize ‖w‖², shrinks weights each step, smoother functions; = Gaussian prior (MAP).
4. **L1 vs L2?** L1 gives exact zeros (sparse); L2 shrinks smoothly.
5. **How does dropout work, and what changes at test time?** Random zeroing during training with 1/(1 − p) scaling; at test time all units, no scaling (inverted dropout).
6. **Why does dropout help?** Prevents co-adaptation; approximates an ensemble of sub-networks.
7. **Why might an LLM use no dropout?** ~1 epoch on huge data → underfitting regime.
8. **What is early stopping?** Keep the best-val checkpoint, stop after no improvement.
9. **What's the best regularizer?** More (and cleaner, deduplicated) data.
10. **What is double descent?** Test error falls again as models become heavily over-parameterized.
11. **Why do we need both a validation and a test set?** Val is used for decisions, so it becomes optimistic; test stays untouched.

## 10. Self-check

1. Dropout p = 0.2: a kept activation of 4 becomes? (4 / 0.8 = 5)
2. Same activation at inference? (4, unchanged)
3. Train loss 0.2, val loss 1.5. Diagnosis and two fixes? (Overfitting; more data / augmentation, weight decay, dropout, early stopping, smaller model)
4. Train 2.1, val 2.2, both flat. Diagnosis? (Underfitting: bigger model, train longer, tune LR)
5. Weight decay λ = 0.1, η = 0.01, gradient 0: what happens to w = 2 in one plain SGD step? (w = (1 − 0.001)·2 = 1.998)
