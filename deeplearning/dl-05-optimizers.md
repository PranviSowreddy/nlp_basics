# DL Lesson 5: Optimizers and Learning-Rate Schedules

## 1. Gradient descent and the learning rate

**w ← w − η · ∇L(w)**. The gradient points uphill; step the other way. η (the learning rate) is the single most important hyperparameter.

Toy example: L(w) = w², gradient 2w, start at w = 1 (verified in Python):
| η | w after steps 1–5 | Behaviour |
|---|---|---|
| 0.1 | 0.8, 0.64, 0.51, 0.41, 0.33 | slow, steady |
| 0.5 | 0, 0, 0, … | perfect (lucky: exactly 1/curvature) |
| 0.9 | −0.8, 0.64, −0.51, 0.41, −0.33 | **oscillates** across the valley |
| 1.1 | −1.2, 1.44, −1.73, 2.07, −2.49 | **diverges** (loss explodes → NaN) |

Rule: for curvature c, GD is stable only if η < 2/c. Too small = slow; too big = oscillate or diverge. In a real network curvature differs wildly between directions, so one η is too big for some and too small for others. Everything below is about dealing with that.

## 2. Batch, stochastic and mini-batch GD

| Variant | Gradient from | Pros / cons |
|---|---|---|
| Batch GD | the whole dataset | exact but one step per epoch, impossible at scale |
| SGD (strict) | one example | cheap, very noisy |
| **Mini-batch SGD** | B examples (32–4096) | the standard; uses GPU matmuls (Lesson 1 doubt) |

"SGD" in practice means mini-batch. The mini-batch gradient is an **unbiased but noisy** estimate of the true gradient; noise shrinks like 1/√B. Some noise is helpful: it can bounce out of sharp minima, which tend to generalize worse than flat ones.

**Batch size vs LR:** bigger batch → less noise → you can use a larger LR. Linear scaling rule (Goyal et al.): multiply B by k, multiply LR by k (with warmup). Holds up to a point.

**Epoch / step / iteration:** a step = one update = one mini-batch. My run: 31,250 steps × 32 sequences × 512 tokens = **512M tokens ≈ 1 epoch** of the 500M-token corpus.

## 3. Momentum

Plain SGD zig-zags in narrow valleys (steep across, shallow along). Momentum keeps a running **velocity**:

**v ← β·v + g**, **w ← w − η·v** (β ≈ 0.9)

- Like a heavy ball rolling downhill: consistent directions **accumulate**, oscillating directions **cancel**.
- With β = 0.9, the velocity is roughly the sum of the last ~10 gradients (1/(1 − β)).

Toy check (verified): a long narrow bowl L = ½(x² + 25y²) from (10, 1), stop when both |x|, |y| < 0.01, best LR for each:
- Plain GD: **87 steps** (LR capped at ~2/25 by the steep y direction, so x crawls)
- Momentum β = 0.5: **15 steps**
- Momentum β = 0.9: 55 steps (overshoots on this tiny problem; on real nets 0.9 is standard)

**Nesterov momentum**: compute the gradient at the look-ahead point w − ηβv. Slightly better correction, same cost.

### Summary to remember: Momentum in one box (SGD with momentum)

**Problem:** SGD uses only the current gradient, so it can oscillate when gradients keep changing direction.
**Solution:** remember previous gradients using a velocity variable.

**Formulas:**
1. Update velocity: **v_t = β·v_{t−1} + g_t**
2. Update weights: **w_t = w_{t−1} − η·v_t**

Where:
- v_t = accumulated gradient (velocity)
- g_t = current gradient
- β = momentum coefficient (usually 0.9)
- η = learning rate

**Intuition:**
- Consistent gradients → velocity builds up → faster movement (g = 1 every step: v → 10 with β = 0.9).
- Oscillating gradients → partially cancel → less bouncing (g = ±4: v settles at ±2.1).

## 4. Adaptive learning rates: AdaGrad → RMSProp

Idea: give each parameter **its own step size**, smaller for parameters with large or frequent gradients.

- **AdaGrad**: divide by √(sum of all past g²). Great for sparse features (rare words get big steps), but the sum only grows, so the LR decays to ~0 and learning stops.
- **RMSProp** (Hinton): use an **exponential moving average** of g² instead of the sum:
  s ← ρ·s + (1 − ρ)·g², w ← w − η·g / (√s + ε). Forgets old history, so the LR doesn't die.

## 5. Adam = momentum + RMSProp (Kingma & Ba, 2014)

For each parameter:
1. m ← β₁·m + (1 − β₁)·g  (first moment: smoothed gradient, the momentum part)
2. v ← β₂·v + (1 − β₂)·g²  (second moment: smoothed squared gradient, the RMSProp part)
3. **Bias correction**: m̂ = m / (1 − β₁ᵗ), v̂ = v / (1 − β₂ᵗ)
4. **w ← w − η · m̂ / (√v̂ + ε)**

Defaults: β₁ = 0.9, β₂ = 0.999, ε = 1e-8. **My model: β₂ = 0.95** (GPT-3 / LLM practice).

**Why bias correction?** m and v start at 0, so early on they're biased toward 0. At step 1 with β₁ = 0.9, m = 0.1·g (10× too small). Dividing by (1 − 0.9¹) = 0.1 fixes it.

**Key property: the step size is ≈ η, whatever the gradient's scale.** Verified, step 1 with β = (0.9, 0.95):
| gradient g | raw m | raw v | m̂ / √v̂ (step in units of η) |
|---|---|---|---|
| 100 | 10 | 500 | **1.0** |
| 0.001 | 0.0001 | 5e-8 | **1.0** |
Tiny gradients and huge gradients both move the weight by about η. That's why Adam is robust to badly scaled layers and needs less LR tuning, and why η = 3e-4 means "each weight moves at most roughly 3e-4 per step".

**Why β₂ = 0.95 for LLMs?** v reacts faster (averages ~20 steps instead of ~1000). When a gradient suddenly spikes, a slow v is still small, so m̂/√v̂ is huge → big unstable update → loss spike. A faster v catches up, which improves stability.

**Memory cost:** Adam stores m and v for every parameter = **2 extra copies of the model**. My model in fp32: params 101 MB + grads 101 MB + Adam state 202 MB ≈ **0.4 GB** before activations. For a 7B model in mixed precision this is the dominant cost, which is why people use 8-bit Adam, ZeRO sharding, or Adafactor.

### Summary to remember: Adam in one box

**Adam = Momentum + Adaptive Learning Rate.** It maintains two moving averages for every parameter:
1. **First moment (m):** average gradient → remembers **direction** (the momentum part).
2. **Second moment (v):** average squared gradient → tracks gradient **magnitude** (the RMSProp part).
3. **Bias correction:** m̂ = m/(1 − β₁ᵗ), v̂ = v/(1 − β₂ᵗ) corrects the early underestimation, because both averages start at zero.

Then it updates the weights with: **w ← w − η · m̂ / (√v̂ + ε)**

**Why Adam?**
- Smooths noisy gradients (m averages them).
- Adapts step sizes for individual parameters (divide by √v̂).
- Handles different gradient magnitudes (step ≈ η whether g is 100 or 0.001).

**Remember for interviews:** Adam combines momentum with adaptive learning rates.

## 6. AdamW: weight decay done right (Loshchilov & Hutter, 2017)

Weight decay = shrink weights toward 0 each step (regularization, Lesson 8).

- **L2 in the loss** (adds λw to the gradient) + Adam: the decay term gets divided by √v̂ too, so parameters with big gradients are barely regularized. Not what we want.
- **AdamW decouples it**: do the Adam step on the loss gradient only, then separately **w ← w − η·λ·w**. Every weight is shrunk at the same rate.

With plain SGD the two are equivalent; with Adam they aren't. AdamW is the default for transformers.

**What to decay** (my code does exactly this): weight decay only on **2-D weight matrices** (linear layers, embeddings), **not** on biases or LayerNorm gains/biases. Decaying a LayerNorm gain toward 0 would just shrink activations, and biases don't contribute to overfitting the way big weight matrices do.

### Summary to remember: AdamW in one box

**1. What is weight decay?** Gradually shrinking model weights toward zero. Suppose w = 10 and we want to slightly reduce its magnitude during training. The weight decay update is **w ← w − η·λ·w** (η = learning rate, λ = weight decay strength, w = current weight). Essentially, it penalizes unnecessarily large weights.

**2. What's wrong with ordinary Adam + L2 regularization?**
L2 adds a penalty to the loss: L_total = L + (λ/2)·w². Differentiating: g_total = g + λw. So Adam receives the combined gradient **g + λw**.
Problem: Adam divides the gradient by its moving average of squared gradients, so it normalizes **both** the actual loss gradient **and** the weight-decay contribution. The effective weight decay then depends on the gradient magnitude.

Example: λ = 0.1, w = 1 → decay contribution λw = 0.1.
- Case 1, large gradient g = 100: combined 100.1; decay share 0.1/100.1 ≈ **0.1%** → almost no regularization.
- Case 2, small gradient g = 0.01: combined 0.11; decay share 0.1/0.11 ≈ **91%** → decay dominates.
Weight decay behaves differently depending on the gradient magnitude.

**3. How AdamW fixes it:** separate the two operations. (1) Adam computes its update from the actual loss gradient only. (2) Weight decay is applied separately:

**w_t = w_{t−1} − η · m̂_t / (√v̂_t + ε) − η·λ·w_{t−1}**

The last term is the independent weight decay. With η = 3e-4, λ = 0.1, w = 1: decay = 3e-4 × 0.1 × 1 = **0.00003**, independent of the gradient magnitude.

| Adam + L2 | AdamW |
|---|---|
| Decay added to the gradient | Decay applied separately |
| Adam normalizes both together | Adam normalizes only the loss gradient |
| Effective decay depends on the gradient | Decay is decoupled from the gradient |

**4. Why AdamW matters for transformers:** millions or billions of parameters with very different gradient magnitudes. AdamW gives adaptive updates (Adam), independent weight decay, and better control over regularization. It's the standard for GPT-style LMs.

PyTorch (simple version, decays every parameter):
```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
```
My `train.py` does it more carefully, with two parameter groups so biases and LayerNorm (1-D params) get no decay:
```python
decay    = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
optimizer = AdamW([{"params": decay, "weight_decay": 0.1},
                   {"params": no_decay, "weight_decay": 0.0}],
                  lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
```

**Interview takeaway:** AdamW decouples weight decay from the gradient-based update. Instead of adding L2 to Adam's gradient, it applies weight decay separately, so Adam's adaptive normalization can't change its effect.

Remember:
- Momentum → remembers gradient direction.
- Adam → momentum + adaptive scaling.
- AdamW → Adam + decoupled weight decay.

## 7. Learning-rate schedules

A fixed LR is a compromise: high LR makes fast progress early but bounces around the minimum late. So we change it over training.

**Warmup** (linear from 0 to max over the first few thousand steps):
- At step 0 the weights are random and Adam's v estimates are based on very few steps, so updates can be huge and erratic. Starting small lets the statistics settle.
- Especially important for transformers (post-norm ones were famously unstable without it).

**Decay after warmup:**
| Schedule | Shape |
|---|---|
| Step decay | ×0.1 at fixed epochs (classic ResNet training) |
| **Cosine** | smooth half-cosine from max to min (my model, GPT-3, Llama) |
| Linear decay | straight line to 0 (BERT) |
| Inverse √step | original Transformer |
| Warmup-stable-decay (WSD) | flat, then a short decay at the end; easy to extend training |

**My schedule** (from `train.py`), max 3e-4, min 3e-5, warmup 2,000, total 31,250:
lr(s) = max · s/2000 for s < 2000; then min + (max − min) · ½(1 + cos(π · progress))

| step | 0 | 1,000 | 2,000 | 9,312 | 16,625 | 23,937 | 31,250 |
|---|---|---|---|---|---|---|---|
| LR | 0 | 1.5e-4 | **3.0e-4** | 2.6e-4 | 1.65e-4 | 7.0e-5 | **3.0e-5** |

(At the halfway point of the decay the LR is exactly the average of max and min: 1.65e-4.)

**LR range test** ("LR finder"): increase LR exponentially over a few hundred steps, plot loss, pick a value a bit below where loss starts rising.

### Summary to remember: LR schedules

Change the learning rate during training.
- **Warmup:** start small, gradually increase the LR to avoid unstable early updates.
- **Cosine decay:** gradually decrease the LR so training settles into a minimum.

My schedule:
- Steps 0–2,000: warmup (LR 0 → 3e-4).
- Steps 2,000–31,250: cosine decay (3e-4 → 3e-5).

Other schedules: step decay, linear, inverse square root, WSD.

## 8. Gradient clipping

Prevents exploding gradients by limiting their norm:

**g_new = g · min(1, c / ‖g‖)**

My model uses **c = 1.0** (`torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`).
- Norm ≤ 1: unchanged.
- Norm > 1: scaled down to norm 1.

Worked example: g = (3, 4), ‖g‖ = 5 > 1 → g_new = (3, 4) × 1/5 = **(0.6, 0.8)**, norm 1, same direction. g = (0.3, 0.4), norm 0.5 → unchanged.

Detail: `clip_grad_norm_` uses the **total norm over all parameters together** (as if every gradient were one long vector), so the whole update is scaled by one factor and the relative sizes between layers are kept. It's called after `loss.backward()` and before `optimizer.step()`. More on why gradients explode: `rnn-lstm.md` section 4.

### Summary to remember
- LR schedule → controls update size over training.
- Clipping → prevents excessively large gradient updates.
- Clipping preserves gradient direction.

## Doubt: detailed walkthrough with number traces (verified in Python)

### A. Why one learning rate isn't enough
Picture the loss surface as a valley that is **steep across** and **gentle along** its floor. The steep direction limits η (η < 2/curvature, or you bounce wall to wall). With that small η, progress along the gentle floor is painfully slow. Every optimizer after plain SGD fixes this: momentum by averaging away the bouncing, Adam by giving every parameter its own step size.

### B. Momentum, step by step (v ← 0.9·v + g)
**Consistent gradient** (g = 1 every step): v = 1, 1.9, 2.71, 3.44, 4.10, … → approaches **10** (= 1/(1 − 0.9)). The ball speeds up: up to 10× the plain step in a direction the gradient keeps agreeing on.

**Oscillating gradient** (g = +4, −4, +4, …, bouncing across the valley): v = 4, −0.4, 3.64, −0.72, 3.35, −0.99, … → settles at **±2.1**. The bouncing is **damped** to about half of |g|.

So momentum amplifies the consistent direction ~10× and shrinks the bouncing direction to ~0.5×: a ~20× relative boost to the direction that matters.

### C. Adam, step by step (β₁ = 0.9, β₂ = 0.95, η = 0.01)
Two parameters with very different gradient scales, each gradient constant:

| | step | raw m | raw v | m̂ | v̂ | update = η·m̂/√v̂ |
|---|---|---|---|---|---|---|
| big param, g = 10 | 1 | 1.0 | 5.0 | 10 | 100 | **0.01** |
| | 2 | 1.9 | 9.75 | 10 | 100 | **0.01** |
| | 3 | 2.71 | 14.26 | 10 | 100 | **0.01** |
| small param, g = 0.1 | 1 | 0.01 | 0.0005 | 0.1 | 0.01 | **0.01** |
| | 2 | 0.019 | 0.00098 | 0.1 | 0.01 | **0.01** |
| | 3 | 0.0271 | 0.00143 | 0.1 | 0.01 | **0.01** |

What to notice:
- **Raw m and v are far too small early** (m = 1.0 when the true gradient is 10). Bias correction divides by (1 − βᵗ) and recovers m̂ = 10, v̂ = 100 exactly.
- **Both parameters move by exactly η = 0.01.** m̂/√v̂ = g/|g| = ±1 for a steady gradient.
- Plain SGD with the same η would move them by 0.1 and 0.001: a **100× difference**, purely from gradient scale. Adam removes it.

**Noisy gradient** (g = +1, −1, +1, −1): Adam's update in units of η goes 1.0, −0.05, 0.34, −0.05. v̂ stays at 1 (it sees the magnitude), but m̂ averages toward 0 (the signs cancel). So **m̂/√v̂ acts like a signal-to-noise ratio**: ±1 when the gradient is consistent, near 0 when it's just noise.

Interview line: "Adam's update is roughly η times the gradient's signal-to-noise ratio, per parameter, so the step size is set by the LR, not by how big the raw gradients are."

### D. Why AdamW and not L2 inside Adam (λ = 0.1, η = 3e-4, w = 1)
With L2, the gradient becomes g + λw, and Adam normalizes the **whole thing**, so every step is still ≈ η = 3e-4. How much of that step is "decay"?
- Parameter with g = 100: decay share = 0.1 / 100.1 ≈ **0.1%** → almost no regularization.
- Parameter with g = 0.01: decay share = 0.1 / 0.11 ≈ **91%** → heavily regularized.
So regularization strength depends on gradient size, which is arbitrary.

AdamW: Adam step on g only, then w ← w − η·λ·w = **3e-5 for both parameters**. Same decay for every weight, as intended.

### E. Warmup and cosine, intuitively
- Step 0: random weights, and Adam's v̂ is estimated from one gradient. If that gradient is atypically small in some coordinate, m̂/√v̂ can be large and erratic. Warmup keeps η tiny (my run: 1.5e-4 at step 1,000, full 3e-4 only at step 2,000) until the statistics settle and the network leaves the chaotic initial region.
- Cosine: stays near the peak for a long time (2.6e-4 at 25% of the decay), drops through the middle, and flattens near the end (7e-5 at 75%, 3e-5 at the end). High LR = big noisy steps that explore and escape sharp minima; low LR at the end = small steps that settle into the bottom of a basin, which is where most of the final loss drop happens.

## 9. Which optimizer when (cheat sheet)

| Situation | Usual choice |
|---|---|
| Transformers / LLMs | AdamW, β = (0.9, 0.95), wd 0.1, warmup + cosine, clip 1.0 |
| CNNs on ImageNet | SGD + momentum 0.9 (+ Nesterov), step or cosine decay; often generalizes slightly better than Adam |
| Fine-tuning a pretrained model | AdamW with a **small** LR (1e-5 to 5e-5), short warmup |
| Memory-limited huge models | Adafactor, 8-bit Adam, ZeRO |
| Newer, worth naming | Lion (sign-based, less memory), Muon (orthogonalized updates for matrices) |

## 10. Connection to my project

- **Pretraining**: AdamW, lr 3e-4 → 3e-5, warmup 2,000, cosine, β = (0.9, 0.95), ε = 1e-8, weight decay 0.1 on matrices only, clip 1.0, batch 32 × 512 = 16,384 tokens per step, 31,250 steps.
- **SFT**: a **fresh** AdamW (old m, v thrown away), much lower peak LR 5e-5 → 5e-6, 10% warmup (150 steps), 1,500 steps. Low LR avoids catastrophic forgetting of pretraining.
- 3e-4 is a typical peak for a ~25M-param model; bigger models use smaller peaks (GPT-3 175B used 6e-5) because each step moves more weights in a correlated way.
- If asked "why warmup?": random init + Adam's unreliable early v → huge first updates; warmup avoids early loss spikes.
- Possible weak spot: β₂, warmup and peak LR came from GPT-style defaults, not a sweep. Say so honestly, and say what you'd sweep (peak LR first).

## 11. Likely interview questions

1. **What happens if the LR is too high / too low?** Oscillation or divergence / slow progress, stuck early.
2. **Why mini-batches?** GPU efficiency, many updates per epoch, noise that helps generalization.
3. **What does momentum do?** Averages gradients over time: speeds up consistent directions, damps oscillation.
4. **Explain Adam.** Momentum (m) + per-parameter scaling by RMS of recent gradients (v) + bias correction; step ≈ η regardless of gradient scale.
5. **Why bias correction?** m, v start at 0 and are biased low early on.
6. **Adam vs AdamW?** AdamW decouples weight decay from the adaptive scaling, so all weights are regularized equally.
7. **Why not decay biases / LayerNorm?** They don't cause overfitting; shrinking LN gains just distorts activations.
8. **Why warmup?** Early Adam statistics are unreliable and the network is random; small LR first avoids blow-ups.
9. **Why cosine decay?** High LR early to explore, low LR late to settle into a minimum; smooth, no tuning of step points.
10. **Memory cost of Adam?** 2 extra floats per parameter.
11. **SGD vs Adam?** Adam converges faster with less tuning (default for transformers); SGD + momentum often generalizes a bit better on vision.
12. **Why a lower LR for fine-tuning?** Stay close to pretrained weights, avoid catastrophic forgetting.

## 12. Self-check

1. L(w) = 2w² (curvature 4). Largest stable LR for GD? (2/4 = 0.5)
2. Momentum β = 0.9, the gradient is constant g forever. What does v converge to? (g / (1 − β) = 10g)
3. Adam step 1, β₁ = 0.9: raw m = ? and m̂ = ? for gradient g = 4. (0.4 and 4)
4. My schedule at step 500? (3e-4 × 500/2000 = 7.5e-5)
5. Adam state size for a 100M-param model in fp32? (2 × 100M × 4 bytes = 800 MB)
