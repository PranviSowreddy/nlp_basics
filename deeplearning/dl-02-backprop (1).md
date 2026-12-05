# DL Lesson 2: Backpropagation and Computational Graphs

## 1. The goal

Training = find weights that make the loss L small. Gradient descent does it one step at a time:

**w ← w − η · ∂L/∂w**

∂L/∂w says "if I nudge this weight up a tiny bit, how much does the loss change?" Move against it. The problem: a network has millions of weights (25.3M in my LM). **Backpropagation computes all of these gradients in one backward pass**, for about the cost of one or two forward passes.

## 2. The one tool: the chain rule

If L depends on z, and z depends on w: **∂L/∂w = ∂L/∂z · ∂z/∂w**.

A network is a long chain of simple functions (matmul → add bias → ReLU → matmul → sigmoid → loss), so a gradient is a **product of local derivatives** along the path from the loss back to the weight. If a variable feeds into several places, **add** the gradients from each path.

## 3. Computational graph: a tiny scalar example

f = (a + b) · c, with a = 2, b = −1, c = 3.

**Forward** (left to right): q = a + b = 1, f = q · c = 3.

**Backward** (right to left), starting with ∂f/∂f = 1:
- f = q·c → ∂f/∂c = q = **1**, ∂f/∂q = c = **3**
- q = a + b → ∂q/∂a = 1, ∂q/∂b = 1 → ∂f/∂a = 3·1 = **3**, ∂f/∂b = **3**

Check: raise a by 0.01 → q = 1.01 → f = 3.03, change 0.03 = 3 × 0.01 ✓.

### Patterns worth memorizing ("gate" intuition)
| Node | Backward rule |
|---|---|
| add (x + y) | **copies** the incoming gradient to both inputs |
| multiply (x · y) | **swaps**: x gets grad·y, y gets grad·x |
| ReLU | passes the gradient where input > 0, **blocks** it (0) where input ≤ 0 |
| max | sends the gradient only to the input that won |
| a variable used twice | **sum** the gradients from both uses |

## 4. Backprop through the Lesson 1 network (verified in Python and PyTorch)

Network: x = (1, 2) → z₁ = W₁x + b₁ → h = ReLU(z₁) → z₂ = W₂·h + b₂ → p = σ(z₂).
W₁ = [[0.5, −1], [1, 0.5]], b₁ = (0, −1), W₂ = (1, −1), b₂ = 0.5. True label **y = 1**.

**Forward:** z₁ = (−1.5, 1.0), h = (0, 1), z₂ = −0.5, p = 0.378.
**Loss** (binary cross-entropy): L = −ln p = −ln 0.378 = **0.974**.

**Backward, one step at a time:**

1. **Loss + sigmoid together:** ∂L/∂z₂ = p − y = 0.378 − 1 = **−0.622**
   (The famous clean result: sigmoid + BCE, and softmax + cross-entropy, both give "prediction − target". Negative means "increase z₂".)
2. **Output layer** (z₂ = W₂·h + b₂):
   - ∂L/∂W₂ = ∂L/∂z₂ · h = −0.622 · (0, 1) = **(0, −0.622)**
   - ∂L/∂b₂ = ∂L/∂z₂ = **−0.622**
   - ∂L/∂h = ∂L/∂z₂ · W₂ = −0.622 · (1, −1) = **(−0.622, 0.622)** ← passed down
3. **ReLU:** ∂L/∂z₁ = ∂L/∂h ⊙ [z₁ > 0] = (−0.622, 0.622) ⊙ (0, 1) = **(0, 0.622)**
   The first neuron was off (z = −1.5), so it gets **no gradient**: its weights won't change from this example.
4. **Hidden layer** (z₁ = W₁x + b₁):
   - ∂L/∂W₁ = outer(∂L/∂z₁, x) = **[[0, 0], [0.622, 1.245]]**
   - ∂L/∂b₁ = **(0, 0.622)**

**Gradient check** (numerical, nudging W₁[1,1] by ±10⁻⁵): (L₊ − L₋)/2ε = 1.2449 ✓ matches. PyTorch's `loss.backward()` gives the same numbers.

**One update with η = 0.1:** new p = **0.494**, new loss = **0.706** (was 0.974). The network moved toward the right answer.

Intuition check: W₁[1,1] has a positive gradient, so it decreases. That lowers h₂ → z₂ = −h₂ + 0.5 goes up → p goes up ✓.

### The general layer rules (matrix form)
For a linear layer z = Wx + b with upstream gradient δ = ∂L/∂z:
- **∂L/∂W = δ xᵀ** (outer product: "error × input")
- **∂L/∂b = δ**
- **∂L/∂x = Wᵀ δ** (send the error back through the transposed weights)

With a batch X (B × n): ∂L/∂W = δᵀX (sums over the batch), ∂L/∂b = sum of δ over the batch.

## 5. Why "backward"? Reverse-mode vs forward-mode

- There is **one scalar output (the loss)** and **millions of inputs (the weights)**.
- **Reverse mode** (backprop): one backward pass gives ∂L/∂(every weight).
- Forward mode would need one pass **per weight**: 25M passes for my model.
- Cost: backward ≈ **2× forward** in FLOPs (two matmuls per layer: one for ∂W, one for ∂x). So training ≈ 3× the compute of inference per token. This is where "6 × params × tokens" training FLOPs comes from (2 forward + 4 backward).

### Doubt: what is a logit, and why is backward ≈ 2 matmuls?

**Logit:** simply the **raw output before applying sigmoid** (or softmax). In section 4, z₂ = −0.5 is the logit; p = σ(z₂) = 0.378 is the probability. For an LM, the logits are the 12,000 raw scores from the head, before softmax. PyTorch losses like `binary_cross_entropy_with_logits` and `cross_entropy` take logits, not probabilities, for numerical stability.

**Why backward costs about 2× forward.** Consider a linear layer **z = Wx**.

During **forward propagation** we calculate one matmul:
- **z = Wx**

During **backward propagation** (given δ = ∂L/∂z from the layer above) we need two things:
1. Gradient with respect to the **weights** (to update this layer): **∂L/∂W = δ xᵀ**
2. Gradient with respect to the **input** (to pass the error to the layer below): **∂L/∂x = Wᵀ δ**

These require **approximately two matrix multiplications**, each the same size as the forward one. So backward ≈ 2× forward, and one training step ≈ 3× forward.

With a batch (X is B × n, W is m × n, Z = XWᵀ is B × m, δ is B × m):
| Pass | Operation | Shape | FLOPs |
|---|---|---|---|
| Forward | Z = XWᵀ | (B×n)(n×m) | 2·B·n·m |
| Backward, weights | ∂W = δᵀX | (m×B)(B×n) | 2·B·n·m |
| Backward, input | ∂X = δW | (B×m)(m×n) | 2·B·n·m |

Per parameter per token: forward 2 FLOPs + backward 4 FLOPs = **6 FLOPs → training compute ≈ 6 × params × tokens.**

The **first layer** doesn't need ∂X (nothing below it to update), so its backward is only one matmul. Every other layer needs both.

## 6. Memory: why training needs more GPU RAM than inference

The backward pass needs the **forward activations** (x for ∂W, z₁ for the ReLU mask, p for p − y). So every layer's activations are **stored** during the forward pass.
- Memory grows with batch × sequence length × layers.
- **Gradient checkpointing**: store only some activations and recompute the rest during backward. Trades ~30% more compute for much less memory.
- At inference you need no backward, so wrap in `torch.no_grad()` and nothing is stored.

## 7. Autograd in PyTorch

PyTorch builds the graph **as your forward code runs** (define-by-run). Each tensor op records its backward function.

```python
import torch
x  = torch.tensor([1., 2.])
W1 = torch.tensor([[0.5, -1.], [1., 0.5]], requires_grad=True)  # track gradients
b1 = torch.tensor([0., -1.], requires_grad=True)
W2 = torch.tensor([1., -1.], requires_grad=True)
b2 = torch.tensor(0.5, requires_grad=True)

h  = torch.relu(W1 @ x + b1)          # forward: graph is recorded
z2 = W2 @ h + b2                       # logit
loss = torch.nn.functional.binary_cross_entropy_with_logits(z2, torch.tensor(1.))
loss.backward()                        # backprop: fills .grad of every leaf
print(loss.item())   # 0.9741
print(W1.grad)       # [[0, 0], [0.6225, 1.2449]]
print(W2.grad)       # [0, -0.6225]
```
Line by line:
- `requires_grad=True`: "this is a parameter; record operations on it".
- `binary_cross_entropy_with_logits` takes the **logit**, not p: it fuses sigmoid + log for numerical stability (avoids log(0)).
- `loss.backward()`: walks the recorded graph in reverse, applying the chain rule, and **adds** into each `.grad`.
- `.grad` **accumulates**. That's why the training loop calls `optimizer.zero_grad()` every step. (Accumulation is also a feature: gradient accumulation over several mini-batches = a bigger effective batch.)

In my training loop: `optimizer.zero_grad()` → `loss.backward()` → `clip_grad_norm_(…, 1.0)` → `optimizer.step()`.

## 8. Problems that come from the chain rule

The gradient at an early layer is a **product of many local derivatives**, one per layer:
- Factors mostly < 1 → **vanishing** gradients (early layers stop learning). Sigmoid's derivative is at most 0.25, so 10 sigmoid layers give at most 0.25¹⁰ ≈ 10⁻⁶.
- Factors mostly > 1 → **exploding** gradients (NaN loss).
- **Dead ReLU**: a neuron whose z is negative for every input gets zero gradient forever (step 3 above, but permanently).

Fixes come in later lessons: ReLU/GELU (L3), good initialization and residual connections (L6), normalization (L7), gradient clipping (already in `rnn-lstm.md`). The RNN version of this problem is in `rnn-lstm.md` section 4.

## 9. Connection to my project

- Every `loss.backward()` in `train.py` computes 25.3M gradients through 6 transformer blocks with this exact rule set: linear layers (δxᵀ, Wᵀδ), GELU, LayerNorm, softmax in attention, and **residual connections**, which are "add" nodes, so they **copy the gradient straight through** to earlier layers. That's why a deep transformer trains at all (Lesson 6).
- **Tied embeddings**: the same matrix is used as the input embedding and the LM head, so its gradient is the **sum** from both uses (the "used twice" rule).
- **SFT prompt masking**: targets of −1 are ignored, so those positions contribute **zero** gradient; only the answer tokens send error back.
- Training compute estimate: 6 × 25.3M params × 512M tokens ≈ **7.8 × 10¹⁶ FLOPs**.

## 10. Likely interview questions

1. **What is backprop?** Reverse-mode automatic differentiation: chain rule applied from the loss back through the graph, reusing intermediate results, giving all gradients in one pass.
2. **Why is it efficient?** One scalar output, many parameters; reverse mode costs ~2× forward, independent of the number of parameters.
3. **Gradient of a linear layer?** ∂W = δxᵀ, ∂b = δ, ∂x = Wᵀδ.
4. **Gradient of softmax + cross-entropy w.r.t. logits?** p − y (one-hot y).
5. **Why does training use more memory than inference?** Activations are stored for the backward pass; plus gradients and optimizer state (Adam: 2 extra copies of the params).
6. **Why `zero_grad()`?** `.grad` accumulates across `backward()` calls.
7. **How do you check a backprop implementation?** Numerical gradient check with central differences, (L(w+ε) − L(w−ε))/2ε.
8. **What causes vanishing / exploding gradients?** Products of many per-layer factors below / above 1.
9. **What does a residual connection do to the gradient?** The add node copies the gradient unchanged to the skip path, so early layers always receive signal.

## 11. Self-check

1. f = (a · b) + c with a = 3, b = −2, c = 4. Find ∂f/∂a, ∂f/∂b, ∂f/∂c. (−2, 3, 1)
2. In section 4, if y = 0 instead of 1, what is ∂L/∂z₂? (p − 0 = 0.378)
3. Why did W₁'s first row get zero gradient? (The ReLU of neuron 1 was off: z = −1.5.)
4. A linear layer 512 → 2048 receives δ of shape (2048,) and input x of shape (512,). What shapes are ∂W, ∂b, ∂x? ((2048, 512), (2048,), (512,))
