# DL Lesson 3: Activation Functions

## 1. Why we need them (recap)

Without a nonlinearity, any stack of linear layers collapses into one linear layer (Lesson 1). The activation f in h = f(Wx + b) is what lets depth build new features.

What makes a good hidden-layer activation:
- **Nonlinear** (otherwise depth is useless)
- **Gradient doesn't vanish** over a wide range of inputs (Lesson 2: gradients are products of these derivatives)
- **Cheap** to compute
- Ideally **zero-centred** outputs and smooth

## 2. Values table (verified in PyTorch)

| z | −3 | −1 | 0 | 1 | 3 |
|---|---|---|---|---|---|
| sigmoid | 0.047 | 0.269 | 0.5 | 0.731 | 0.953 |
| tanh | −0.995 | −0.762 | 0 | 0.762 | 0.995 |
| ReLU | 0 | 0 | 0 | 1 | 3 |
| Leaky ReLU (0.01) | −0.03 | −0.01 | 0 | 1 | 3 |
| GELU | −0.004 | −0.159 | 0 | 0.841 | 2.996 |
| SiLU / Swish | −0.142 | −0.269 | 0 | 0.731 | 2.858 |

## 3. Sigmoid

**σ(z) = 1 / (1 + e^(−z))**, output in (0, 1). Derivative **σ'(z) = σ(z)(1 − σ(z))**.

- Max derivative is **0.25** (at z = 0). For |z| > 5 it is almost 0: the neuron is **saturated**.
- Stack 10 sigmoid layers → gradient shrinks by at least 0.25¹⁰ ≈ 10⁻⁶: **vanishing gradients**.
- Outputs are always positive (not zero-centred), so all weight gradients into the next layer share one sign, making updates zig-zag.
- `exp` is relatively expensive.

**Still used for:** the **output** of binary classification (gives a probability), and **gates** (LSTM/GRU gates, Lesson 5 of NLP, where a 0–1 "how much to let through" is exactly what you want).

## 4. Tanh

**tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z)) = 2σ(2z) − 1**, output in (−1, 1). Derivative **1 − tanh²(z)**, max **1** at z = 0.

- **Zero-centred** and a stronger gradient than sigmoid, so it trains better.
- Still **saturates** at both ends → still vanishes in deep nets.
- Used in RNN/LSTM hidden states (keeps memory bounded).

## 5. ReLU (the default that made deep nets work, ~2010–2012)

**ReLU(z) = max(0, z)**. Derivative: 1 if z > 0, 0 if z < 0 (at z = 0 pick 0 by convention).

Why it won:
- **No saturation for positive inputs**: gradient is exactly 1, so it passes through many layers without shrinking.
- **Very cheap** (a comparison).
- **Sparse**: about half the units output 0 for a given input.
- AlexNet (2012) reported ~6× faster training than tanh.

Problems:
- **Dying ReLU**: if a neuron's input is negative for every example (e.g. after a big update pushes its bias very negative), its gradient is 0 forever and it never recovers. A high learning rate makes this more common.
- Not zero-centred; not smooth at 0.

## 6. ReLU variants

| Name | Formula | Why |
|---|---|---|
| Leaky ReLU | z if z > 0 else 0.01z | small negative slope → no dead neurons |
| PReLU | z if z > 0 else a·z, a learned | learn the slope |
| ELU | z if z > 0 else α(e^z − 1) | smooth, mean closer to 0 |

## 7. GELU (used in my model, BERT, GPT-2/3)

**GELU(z) = z · Φ(z)**, where Φ is the standard normal CDF (the probability that a N(0,1) sample is < z).

Intuition: scale the input by **how likely it is to be "kept"**. Large positive z → Φ ≈ 1 → output ≈ z (like ReLU). Large negative z → Φ ≈ 0 → output ≈ 0. In between it's a **smooth** curve, and it dips slightly negative (minimum ≈ **−0.17 at z ≈ −0.75**).

Tanh approximation (used in the original GPT-2 code): 0.5·z·(1 + tanh(√(2/π)·(z + 0.044715z³))). Values match exact GELU to about 3 decimals (e.g. at z = −3: −0.0041 vs −0.0036).

Why it helps transformers: smooth everywhere (better-behaved optimization), small negative values keep a gradient for slightly negative inputs (fewer dead units). Empirically a bit better than ReLU for language models.

### Doubt: GELU in depth (interview answer)

**30-second answer:** "GELU is x times Φ(x), the standard normal CDF. It's a smooth version of ReLU: big positive inputs pass through, big negative inputs go to zero, and near zero it weights the input by how likely it is to be kept. Unlike ReLU it has a non-zero gradient for slightly negative inputs and no kink at 0, which makes optimization smoother. BERT and GPT-2 found it worked a bit better than ReLU, so it became the transformer default; my model uses it in the FFN. Newer LLMs use SwiGLU."

**Where it comes from (Hendrycks & Gimpel, 2016):** imagine a stochastic gate that keeps x with probability Φ(x) and zeroes it otherwise (like dropout, but larger inputs are more likely to survive). The **expected output** is x·Φ(x) + 0·(1 − Φ(x)) = **x·Φ(x)**. GELU is that expectation, made deterministic.

**Worked values:** Φ(1) = 0.841 → GELU(1) = 0.841. Φ(−1) = 0.159 → GELU(−1) = −0.159. Φ(3) ≈ 0.9987 → GELU(3) ≈ 2.996.

**Gradient** = Φ(z) + z·φ(z) (φ = normal density). Verified in PyTorch:
| z | −2 | −1 | −0.5 | 0 | 1 |
|---|---|---|---|---|---|
| GELU' | −0.085 | −0.083 | 0.133 | 0.5 | 1.083 |
| ReLU' | 0 | 0 | 0 | 0 (by convention) | 1 |

So slightly negative inputs still get a gradient (no dead units), and the derivative changes smoothly instead of jumping from 0 to 1.

**Why transformers use it:**
1. **Smooth** (differentiable everywhere) → smoother loss landscape, plays well with Adam.
2. **Non-zero gradient for negative inputs** → fewer dead neurons in the wide (2,048-unit) FFN.
3. **Non-monotonic** (small dip to −0.17) → slightly more expressive.
4. **Empirical**: better results in BERT/GPT experiments. Be honest that the main reason is empirical, not a proof.

**Costs:** needs erf (or the tanh approximation), slightly slower than ReLU; negligible next to the matmuls.

## 8. SiLU / Swish and SwiGLU (modern LLMs)

**SiLU(z) = z · σ(z)**. Same shape idea as GELU (σ instead of Φ), slightly cheaper.

**SwiGLU** (Llama, PaLM) is a **gated** FFN, not just an activation:
FFN(x) = W₂ · ( SiLU(W₁x) ⊙ (W₃x) )
- Two parallel projections; one, after SiLU, acts as a gate on the other (element-wise ⊙).
- 3 matrices instead of 2, so hidden size is usually shrunk to ~(2/3)·4d to keep params equal.
- Consistently a bit better than GELU at the same compute.

## 9. Softmax (output layer, and inside attention)

Turns a vector of logits into a probability distribution:
**softmax(z)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ)**

Worked example (verified), logits z = (2, 1, 0.1):
- e^z = (7.39, 2.72, 1.11), sum = 11.21
- softmax = **(0.659, 0.242, 0.099)**

**Temperature**: softmax(z / T)
| T | probabilities |
|---|---|
| 0.5 (sharper) | (0.864, 0.117, 0.019) |
| 1 | (0.659, 0.242, 0.099) |
| 2 (flatter) | (0.502, 0.304, 0.194) |
T → 0 approaches argmax (greedy); large T approaches uniform. This is the `temp` in my `generate.py` sampling.

**Numerical stability**: e^1000 overflows. Since softmax(z) = softmax(z − c) for any constant c, subtract max(z) first: softmax(1000, 999) = softmax(1, 0) = **(0.731, 0.269)**. PyTorch does this internally; `cross_entropy` also fuses log + softmax (log-sum-exp) for the same reason.

**Softmax vs sigmoid:**
- Softmax: classes are **mutually exclusive** (exactly one next token). Outputs sum to 1.
- Sigmoid per output: **multi-label** (each label independently yes/no).
- Softmax over 2 classes = sigmoid of the logit difference: softmax(z₁, z₂)₁ = σ(z₁ − z₂).

Gradient: with cross-entropy, ∂L/∂z = p − y (Lesson 2). That clean form is a big reason softmax + CE is the standard pairing.

## 10. Which activation where (cheat sheet)

| Place | Use |
|---|---|
| Hidden layers, CNNs / MLPs | ReLU (or Leaky ReLU) |
| Transformer FFN | GELU (BERT, GPT-2, my model); SwiGLU (Llama and most current LLMs) |
| Gates (LSTM, GRU, GLU) | sigmoid (or SiLU in SwiGLU) |
| RNN hidden state | tanh |
| Binary / multi-label output | sigmoid |
| Multi-class output, next-token LM | softmax |
| Regression output | none (linear) |
| Attention weights | softmax over keys |

## 11. Connection to my project

- **FFN activation is exact GELU**: `x = F.gelu(x)` in `transformer.py` (PyTorch default, not the tanh approximation). Comment in the code: "GELU is smooth near 0, outperforms ReLU for LMs".
- **Softmax appears in two places**: over the keys in attention, `F.softmax(scores, dim=-1)` with the causal mask setting future scores to −∞ (e^(−∞) = 0), and over the 12,000-token vocabulary at the output (inside `cross_entropy` during training, explicit with temperature during sampling).
- **√d_k scaling** in attention exists to keep softmax out of saturation, the same saturation problem as sigmoid (see `seq2seq-attention.md`).
- If asked "what would you change?": SwiGLU in the FFN (with hidden size ~1,365 to keep params similar) is the standard modern upgrade.

## 12. Likely interview questions

1. **Why does sigmoid cause vanishing gradients?** Max derivative 0.25 and near 0 when saturated; products over layers shrink exponentially.
2. **Why is ReLU better for deep nets?** Gradient 1 for positive inputs, cheap, sparse.
3. **What is a dying ReLU and how do you fix it?** Unit stuck at negative input, zero gradient forever. Leaky ReLU / GELU, lower LR, good init.
4. **What is GELU and why do transformers use it?** z·Φ(z): a smooth, probabilistic ReLU; slightly better for LMs.
5. **Why tanh over sigmoid in hidden layers?** Zero-centred and up to 4× larger gradient.
6. **Softmax vs sigmoid at the output?** Exclusive classes vs independent labels.
7. **How do you compute softmax stably?** Subtract the max logit (log-sum-exp trick).
8. **What does temperature do?** Divides logits; low T sharpens, high T flattens.
9. **What is SwiGLU?** Gated FFN with SiLU: W₂(SiLU(W₁x) ⊙ W₃x).
10. **Why do LSTM gates use sigmoid, not ReLU?** Gates need a bounded 0–1 "fraction to let through".

## 13. Self-check

1. σ(0) and σ'(0)? (0.5 and 0.25)
2. tanh'(0)? (1)
3. Softmax of (1, 1, 1)? (1/3 each). Of (3, 3, 3)? (same: shifting all logits changes nothing)
4. ReLU network: a neuron has pre-activation −2 for every training example. What is its weight gradient? (0: it's dead)
5. Softmax over logits (0, ln 3)? (e^0 = 1, e^(ln 3) = 3 → (0.25, 0.75))
