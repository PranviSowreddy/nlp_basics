# DL Lesson 6: Initialization and Residual Connections

Both topics answer one question: **how do signals and gradients survive a trip through many layers?** Lesson 2 showed that a gradient is a product of per-layer factors; this lesson is about keeping those factors close to 1.

## 1. Why initialization matters

Training starts from the initial weights. Bad starting weights can make a network **untrainable**, before the optimizer gets a chance:
- Activations **explode** (overflow, NaN) or **vanish** (every layer outputs ~0).
- Neurons **saturate** (tanh/sigmoid stuck at ±1, gradient ~0).
- All neurons **learn the same thing** (symmetry).

## 2. Why not initialize everything to zero (or the same value)?

If every weight in a layer is the same, every neuron computes the same output, gets the same gradient, and receives the same update. They stay identical forever: a 2,048-unit layer behaves like **one** unit. **Random init breaks symmetry.**

(Biases can start at 0: the random weights already make neurons different. My model does this.)

## 3. Too big or too small: an experiment (verified in PyTorch)

A 20-layer MLP, 512 units per layer, input with std 1. Std of the activations after layers 1, 5, 10, 20:

| Init | Activation | Layer 1 | Layer 5 | Layer 10 | Layer 20 |
|---|---|---|---|---|---|
| N(0, 1) | tanh | 0.98 | 0.98 | 0.98 | 0.98 ← **saturated**: 91% of outputs have \|tanh\| > 0.99, gradient ≈ 0 |
| std 0.01 | tanh | 0.22 | 6e-4 | 3e-7 | **1e-13** ← vanished |
| **Xavier** (std √(1/n)) | tanh | 0.63 | 0.32 | 0.23 | 0.16 ← healthy (slow decay) |
| N(0, 1) | ReLU | 13 | 9e5 | 1e12 | **1e24** ← exploded |
| std 0.01 | ReLU | 0.13 | 8e-5 | 7e-9 | **7e-17** ← vanished |
| Xavier | ReLU | 0.58 | 0.14 | 0.02 | 7e-4 ← still vanishes (ReLU kills half the signal) |
| **He** (std √(2/n)) | ReLU | 0.83 | 0.84 | 0.86 | 0.88 ← **stable** |

Lesson: the right scale depends on the **width** (n) and the **activation**.

## 4. The math: keep the variance constant

For one neuron z = Σᵢ wᵢxᵢ over n inputs, with independent, zero-mean w and x:

**Var(z) = n · Var(w) · Var(x)**

To keep Var(z) = Var(x) layer after layer, we need **n · Var(w) = 1 → Var(w) = 1/n, std = 1/√n**.

- n = 512 → std = 0.044. With std 1, Var(z) = 512 · Var(x): the signal grows 22× in std **per layer**, which is exactly the explosion in the table.

### Xavier / Glorot init (2010): for tanh, sigmoid, linear
- Forward pass wants Var(w) = 1/n_in; backward pass wants 1/n_out. Compromise: **Var(w) = 2 / (n_in + n_out)**.
- Simple version: std = 1/√n_in.
- Works because tanh ≈ linear near 0.

### He / Kaiming init (2015): for ReLU
- ReLU zeroes half the inputs, which halves the variance. Compensate with a factor 2: **Var(w) = 2 / n_in, std = √(2/n_in)**.
- This is what made very deep ReLU CNNs train from scratch.

### PyTorch defaults
- `nn.Linear`: uniform U(−1/√n_in, 1/√n_in) (Kaiming-uniform with a = √5), std ≈ 1/√(3·n_in). A bit small, fine for shallow nets.
- `nn.Embedding`: **N(0, 1)**, which is large. Tied with the LM head, logits get std ≈ √512 ≈ 23 (estimate), so the step-0 loss is far above ln(V). That's why GPT-style code overrides the defaults.

### Other inits to name
- **Orthogonal** init (RNNs): weight matrix with all singular values 1, so repeated multiplication neither grows nor shrinks.
- **LSUV / data-dependent**: rescale each layer until its activations have unit variance on a real batch.
- **Forget-gate bias = 1** in LSTMs: start by remembering.

### Summary to remember: weight initialization (revision notes)

**1. Why not initialize all weights to zero?**
- All neurons receive identical inputs and produce identical outputs.
- They receive identical gradients and updates.
- They remain identical throughout training.
- A layer with 2,048 neurons effectively behaves like one neuron.
This is the **symmetry problem**. Solution: randomly initialize weights to break symmetry. Biases can start at zero.

**2. Why does initialization scale matter?** We want activation values to stay stable across layers.
| Initialization problem | Result |
|---|---|
| Weights too small | Vanishing activations |
| Weights too large | Exploding activations |
| Large inputs to tanh | Saturation; gradients approach zero |

**3. Variance intuition.** For one neuron z = Σᵢ₌₁ⁿ wᵢxᵢ, with independent, zero-mean inputs and weights:
**Var(z) = n · Var(w) · Var(x)**
To keep the same variance from input to output, Var(z) = Var(x), so n · Var(w) · Var(x) = Var(x), giving **Var(w) = 1/n**. This is the basic intuition behind Xavier initialization.

**4. Xavier initialization (tanh / sigmoid).** Keeps activation variance stable across layers.
- Full formula: **Var(w) = 2 / (n_in + n_out)**
- When input and output dimensions are equal: Var(w) = 1/n, **Std(w) = 1/√n**

**5. He initialization (ReLU).** ReLU(x) = max(0, x): positive values pass through, negative values become zero, so about half the signal is removed for symmetric inputs. To compensate, He doubles the weight variance:
- **Var(w) = 2 / n_in**, **Std(w) = √(2 / n_in)**

**6. Xavier vs He**
| Property | Xavier | He |
|---|---|---|
| Activation | Tanh / Sigmoid | ReLU |
| Variance | 2 / (n_in + n_out) | 2 / n_in |
| Goal | Maintain signal scale | Compensate for ReLU zeroing half the signal |

## 5. Transformer (GPT-2 style) init: what my model does

From `transformer.py`:
- All `nn.Linear` and `nn.Embedding` weights: **N(0, 0.02)**. Biases 0. LayerNorm gain 1, bias 0.
- **Residual output projections** (`W_o` in attention, `fc2` in the FFN): **std = 0.02 / √(2 · n_layers) = 0.02 / √12 = 0.0058**.

Why 0.02? For d = 512, 1/√512 = 0.044, so 0.02 is a bit smaller than Xavier. It's a GPT-2 convention that works across widths, and LayerNorm (Lesson 7) re-scales activations anyway.

**Why scale the residual projections?** Each block **adds** its output to the residual stream. Adding k independent unit-variance contributions makes the std grow like √(k + 1) (verified: 12 additions → std 3.61 ≈ √13; 48 additions → 7.0). My model has 6 blocks × 2 sublayers = **12 additions**, hence the 1/√(2 · n_layers) factor: each addition starts small, so the stream's size stays ~constant at init however deep the model is.

## 6. Residual connections (He et al., ResNet, 2015)

### The degradation problem
Before ResNet: a 56-layer plain CNN had **higher training error** than a 20-layer one. Not overfitting (training error!), but optimization failure: deeper plain nets were harder to train, even though the deeper net could in principle copy the shallow one and set the extra layers to identity.

### The fix: learn a change, not a whole new function
**y = x + F(x)**

- F (a couple of layers) learns the **residual**: what to add to x.
- If a layer isn't useful, F can go to ~0 and the block becomes the identity. Easy to learn "do nothing"; hard to learn identity through a stack of nonlinear layers.

### Why it fixes gradient flow
Backprop through y = x + F(x): **∂y/∂x = I + ∂F/∂x**.

The add node **copies the gradient** straight through (Lesson 2 rule). Over many blocks, the gradient from the loss reaches early layers via the identity path without being multiplied by any weight matrix or activation derivative. So the product of factors (Lesson 2, section 8) has a "1 + something" term at every step instead of "something".

**Experiment** (verified, 30 layers of 256 sigmoid units, Xavier init, same random seed). Gradient norm of the first layer's weights vs the last layer's:
| | first layer | last layer | ratio |
|---|---|---|---|
| Plain | 2.8e-16 | 1,978 | **1e-19** ← first layer learns nothing |
| Residual (h = h + σ(hW)) | 572 | 13,772 | **0.04** ← every layer gets signal |

### Other views
- **Ensemble view**: a ResNet with n blocks has 2ⁿ paths of different lengths; it behaves like an ensemble of shallower networks.
- **Iterative refinement** (the transformer view): the **residual stream** is a shared memory that every sublayer reads from (through LayerNorm) and writes a small update to. Attention heads and MLPs each add their contribution.

### Summary to remember: residual connections

- **Problem:** in deep networks, gradients can become too small as they pass through many layers, so training becomes difficult.
- **Solution:** add a shortcut that lets the input bypass the layer: **y = x + F(x)**
  - x: original input
  - F(x): what the layer learns to change
  - y: output after adding the change

**Why it helps:**
1. If the layer has nothing useful to learn, F(x) = 0, so the output is just x.
2. Gradients get a direct path through the shortcut: **∂y/∂x = 1 + ∂F(x)/∂x** (for vectors, I + the Jacobian of F).

**In my transformer:**
- x₁ = x + Attention(LN(x))
- x₂ = x₁ + FFN(LN(x₁))
Two residual connections per block. With 6 blocks, that's **12 residual additions**.

**Interview takeaway:** residual connections make deep networks easier to optimize by learning *changes* to the input, rather than having every layer relearn the entire representation.

## 7. Residuals in transformers: pre-norm vs post-norm

| | Post-norm (original Transformer, BERT) | Pre-norm (GPT-2 onward, my model) |
|---|---|---|
| Block | x = LN(x + F(x)) | **x = x + F(LN(x))** |
| Identity path | goes through LN every block | **clean**: x passes untouched from input to output |
| Training | needs careful warmup; unstable when deep | stable, deep models train easily |
| Catch | | needs a **final LayerNorm** before the head (my model has one) |

My model (`transformer.py`, lines ~226–231):
```python
x = x + attn_out              # attn_out = attention(ln1(x))
x = x + self.ffn(self.ln2(x)) # pre-norm FFN with residual
```
Normalization itself is Lesson 7.

## 8. Other tools against vanishing / exploding gradients (where each is covered)

| Tool | Lesson |
|---|---|
| ReLU / GELU instead of sigmoid | L3 |
| Good initialization | this lesson |
| Residual connections | this lesson |
| Normalization (BatchNorm, LayerNorm) | L7 |
| Gradient clipping (exploding only) | L5, `rnn-lstm.md` |
| LSTM/GRU gates (RNNs) | `rnn-lstm.md` |
| Warmup | L5 |

## 9. Connection to my project

- **Init**: GPT-2 style N(0, 0.02), biases 0, LayerNorm (1, 0), and W_o / fc2 at 0.02/√12 ≈ 0.0058.
- **Sanity check**: with this init the step-0 loss is ≈ ln(12,000) = **9.39**: the model starts uniform over the vocab. With PyTorch's default N(0, 1) embedding + weight tying, the starting loss is far higher (tested in `code/mini_gpt.py`).
- **Residuals**: pre-norm, 12 residual additions (6 blocks × attention + FFN), final LayerNorm before the tied head. Pre-norm + scaled init + warmup + clipping together are why a 6-layer model trained without loss spikes on a T4.
- **Attention sinks** (found in my attention analysis): some heads put most weight on the first token. One explanation: a head that has nothing useful to add still must output a softmax-weighted average, so it parks its attention on a token whose value contributes little to the residual stream: a "no-op" option, which the residual design makes harmless.

## 10. Likely interview questions

1. **Why not initialize all weights to zero?** Symmetry: identical neurons get identical updates forever.
2. **What goes wrong with too large / too small init?** Exploding or saturating / vanishing activations and gradients.
3. **Derive Xavier init.** Var(z) = n·Var(w)·Var(x); set n·Var(w) = 1 → std = 1/√n (or 2/(n_in + n_out)).
4. **Xavier vs He?** Xavier for tanh/sigmoid; He adds a factor 2 for ReLU because ReLU halves the variance.
5. **What problem did ResNet solve?** Degradation: deeper plain nets had higher *training* error. Residuals make identity easy and give gradients a direct path.
6. **Why do residual connections help gradients?** ∂(x + F(x))/∂x = I + ∂F/∂x: the identity term passes the gradient unchanged.
7. **Pre-norm vs post-norm?** Pre-norm keeps a clean residual path; more stable, needs a final LN.
8. **Why does GPT-2 scale residual projections by 1/√(2N)?** Each of the 2N sublayers adds to the residual stream; scaling keeps the stream's variance from growing with depth.
9. **How can you tell your init is right?** Starting loss ≈ ln(num classes); activation/gradient std roughly constant across layers.

## 11. Self-check

1. Layer with n_in = 1024, ReLU. He std? (√(2/1024) = 0.044)
2. Same layer, tanh, simple Xavier std? (√(1/1024) = 0.031)
3. A 24-layer GPT-2 style model: std for W_o and fc2? (0.02/√48 ≈ 0.0029)
4. Gradient of y = x + F(x) w.r.t. x if ∂F/∂x = 0? (Identity: the gradient passes through unchanged)
5. Why does Xavier still vanish with ReLU in the table? (ReLU halves the variance each layer: 0.5²⁰ in variance)
