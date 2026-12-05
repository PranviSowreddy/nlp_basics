# DL Lesson 1: Neurons, Perceptrons and MLPs

Deep learning fundamentals track (separate numbering from the NLP and LM lessons):
1. Neurons, perceptrons, MLPs ← this lesson
2. Backpropagation and computational graphs
3. Activation functions
4. Loss functions
5. Optimizers and learning-rate schedules
6. Initialization and deep-network gradient flow (residuals)
7. Normalization (BatchNorm, LayerNorm, RMSNorm)
8. Regularization (overfitting, dropout, weight decay, early stopping)
9. CNN basics
10. Training in practice (mixed precision, grad accumulation, debugging a run)

Already covered elsewhere, so not repeated: RNN vanishing gradients and clipping (`rnn-lstm.md`), attention and √d_k (`seq2seq-attention.md`), cross-entropy for LMs and perplexity (`ngram-lm.md`), the transformer in code (`lm-architecture-and-sft-code.md`).

## 1. One artificial neuron

A neuron takes inputs x₁…xₙ, multiplies each by a weight, adds a bias, and passes the sum through an activation function:

**z = w · x + b = w₁x₁ + … + wₙxₙ + b**
**output = f(z)**

- **Weights** say how much each input matters (sign = pushes up or down).
- **Bias** shifts the threshold, so the neuron can fire even when all inputs are 0.
- **f** is the activation (step, sigmoid, ReLU, … Lesson 3).

Geometrically, w · x + b = 0 is a **line** (in 2D), a plane (3D) or a hyperplane. The neuron answers "which side of the line is x on?"

## 2. The perceptron (Rosenblatt, 1958)

A neuron with a **step** activation: output 1 if z > 0, else 0.

**AND gate by hand:** w = (1, 1), b = −1.5.
| x₁ | x₂ | z | out |
|---|---|---|---|
| 0 | 0 | −1.5 | 0 |
| 0 | 1 | −0.5 | 0 |
| 1 | 0 | −0.5 | 0 |
| 1 | 1 | 0.5 | 1 |

**Perceptron learning rule:** for each example, predict ŷ; if wrong, update
**w ← w + η (y − ŷ) x, b ← b + η (y − ŷ)**
(missed a positive → move w toward x; false positive → move w away from x).

Trace on AND, η = 1, starting from w = (0, 0), b = 0 (verified in Python): it makes mistakes for 4 passes, then reaches **w = (2, 1), b = −2** and makes no more errors in pass 5. Check (1,1): 2+1−2 = 1 > 0 ✓; (1,0): 0, not > 0 ✓.

**Perceptron convergence theorem:** if the data is **linearly separable**, this rule finds a separating line in a finite number of steps. If it isn't separable, it never stops changing.

### Doubt: explain the perceptron slowly

**Analogy:** deciding whether to go to a cricket match. Inputs: x₁ = friend is going (0/1), x₂ = weather is good (0/1). Weights: how much you care about each (friend 2, weather 1). Bias: your laziness, −2. Score = 2·x₁ + 1·x₂ − 2. Go only if the score is > 0, so you go only when both are true. That's a perceptron: **weigh the evidence, add a threshold, give a yes/no answer.**

**Bias vs threshold:** "fire if w·x > θ" is the same as "fire if w·x − θ > 0", so b = −θ. A negative bias means the neuron is hard to excite.

**Why the update rule works:** the rule is w ← w + (y − ŷ)x.
- Missed a positive (y=1, ŷ=0): w ← w + x. Next time z changes by x·x = ‖x‖² ≥ 0, so z for that input goes **up**.
- False alarm (y=0, ŷ=1): w ← w − x, so z goes **down**.
- Correct: no change. It learns only from mistakes.
In geometry, each update rotates and shifts the line toward putting the misclassified point on the right side.

**First updates of the AND trace (verified):**
| Step | x | y | z | ŷ | Update → w, b |
|---|---|---|---|---|---|
| 1 | (0,0) | 0 | 0 | 0 | none → (0,0), 0 |
| 2 | (0,1) | 0 | 0 | 0 | none |
| 3 | (1,0) | 0 | 0 | 0 | none |
| 4 | (1,1) | 1 | 0 | 0 | +x, +1 → (1,1), 1 |
| 5 | (0,0) | 0 | 1 | 1 | −x, −1 → (1,1), 0 |
| 6 | (0,1) | 0 | 1 | 1 | −x, −1 → (1,0), −1 |
| 7 | (1,0) | 0 | 0 | 0 | none |
| 8 | (1,1) | 1 | 0 | 0 | +x, +1 → (2,1), 0 |
… and so on until it ends at (2,1), −2 with no mistakes.

**Perceptron vs logistic regression:** same w·x + b, but logistic regression uses a sigmoid (gives a probability) and is trained by gradient descent on cross-entropy. The step function has zero gradient almost everywhere, so you **can't backprop through a perceptron**. That's why MLPs use smooth activations.

**Limits:** only linear boundaries (fails on XOR); no probability or confidence; if the data isn't separable it never settles; the line it finds is just *some* separating line, not the best-margin one (that's what SVMs fix).

### Doubt: why do we need a bias?

- **Without b, every boundary passes through the origin.** w·x = 0 always contains x = 0. In 1D, y = w·x can fit y = 2x but never y = 2x + 1.
- **Example:** the AND perceptron needs b = −1.5. With b = 0, (1,1) and (1,0) can't be split from (0,0) the right way: z(0,0) is always 0.
- **Zero input → fixed output.** Without bias, an all-zero input always gives z = 0: sigmoid outputs exactly 0.5, ReLU outputs 0.
- **Bias sets each neuron's threshold.** ReLU(w·x + b) turns on when w·x > −b. Different biases let different hidden units switch on at different points; that is how the XOR network works (h₂ = ReLU(x₁ + x₂ − 1)).
- **It's cheap:** m extra numbers per layer vs n·m weights. Init to 0 is fine (symmetry is already broken by random weights).

**When biases are dropped:**
- A layer followed by BatchNorm/LayerNorm: the norm subtracts the mean, cancelling any constant bias, and its own β shift does the job.
- Many modern LLMs (PaLM, Llama) use no biases at all: little quality loss, slightly simpler, reported to be more stable.
- **My model:** W_q, W_k, W_v, W_o and the LM head have bias=False; the FFN fc1/fc2 have biases (init 0). Note: the code comment says "following GPT-2", but GPT-2 actually *does* use biases in attention. Say "following later practice (e.g. Llama)" if asked.

## 3. The XOR problem: why one layer isn't enough

| x₁ | x₂ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Plot it: the 1s sit on one diagonal, the 0s on the other. **No single line separates them.** Minsky and Papert (1969) pointed this out, and it helped cause the first "AI winter".

**Fix: add a hidden layer.** Hand-built XOR with ReLU (ReLU(z) = max(0, z)):
- h₁ = ReLU(x₁ + x₂)
- h₂ = ReLU(x₁ + x₂ − 1)
- y = h₁ − 2·h₂

| x₁, x₂ | h₁ | h₂ | y |
|---|---|---|---|
| 0, 0 | 0 | 0 | 0 |
| 0, 1 | 1 | 0 | 1 |
| 1, 0 | 1 | 0 | 1 |
| 1, 1 | 2 | 1 | 0 |

The hidden layer **re-represents** the input so that the problem becomes linear for the output layer. That is the whole point of deep learning: **learn features, then a linear readout on top.**

## 4. The multi-layer perceptron (MLP)

Stack layers. Each layer is a matrix multiply plus bias, then a nonlinearity:

**h₁ = f(W₁x + b₁)**
**h₂ = f(W₂h₁ + b₂)**
**ŷ = W₃h₂ + b₃** (then softmax / sigmoid for classification)

- "Fully connected" / "dense" / `nn.Linear`: every input connects to every output.
- A layer mapping n → m has **n·m weights + m biases**.
- A batch of B inputs is a matrix X (B × n), so the layer is **XWᵀ + b** in one GPU matmul. That's why GPUs suit neural nets.

### Doubt: why is a batched layer "one matmul", and why do GPUs like that?

**One example:** y = Wx + b, a matrix times a vector. W = [[1, 0, 2], [0, 1, −1]] (2 outputs × 3 inputs), b = (1, 0).
- x₁ = (1, 2, 3) → Wx₁ = (7, −1) → y₁ = (8, −1)
- x₂ = (0, 1, 0) → Wx₂ = (0, 1) → y₂ = (1, 1)

**Batch:** stack the examples as rows, X = [[1, 2, 3], [0, 1, 0]] (B × n = 2 × 3). Then **Y = XWᵀ + b** = [[8, −1], [1, 1]]: the same answers in one matrix-matrix multiply (b is broadcast to every row). This is exactly what `nn.Linear` does: input (…, n) → output (…, m).

**Why GPUs:**
1. **Massively parallel, independent work.** Every output entry Y[i, j] is its own dot product (row i of X · row j of W). None depends on another, so thousands of GPU cores compute them at the same time. A CPU has a handful of cores.
2. **Weight reuse (arithmetic intensity).** Loading W from memory is slow. With one example you load all of W to do just one multiply-add per weight, so the chip waits on memory. With B examples, each weight is used B times per load, so the chip spends its time computing.
3. **Specialized hardware.** Tensor cores do small matrix multiplies (e.g. 4×4 blocks in fp16) in one instruction; cuBLAS is heavily tuned for matmul.
4. **Neural nets are mostly matmuls**: linear layers, attention (QKᵀ, ·V), the LM head. Speed up matmul and you speed up nearly everything.

**My project:** batch 32 × 512 tokens = 16,384 token rows. fc1 is one matmul (16,384 × 512) @ (512 × 2,048) ≈ 2·16,384·512·2,048 ≈ **34 GFLOPs**. A T4 peaks around 65 TFLOPS in fp16, so roughly 0.5 ms in theory. In a loop over tokens on a CPU it would take seconds.

Same idea in reverse: this is why RNNs train slowly (step t waits for step t−1), and transformers train fast (all positions in one matmul).

### Worked forward pass (verified in Python)

x = (1, 2). Hidden layer: W₁ = [[0.5, −1], [1, 0.5]], b₁ = (0, −1), ReLU. Output: W₂ = (1, −1), b₂ = 0.5, sigmoid.

1. z₁ = W₁x + b₁ = (0.5·1 − 1·2 + 0, 1·1 + 0.5·2 − 1) = **(−1.5, 1.0)**
2. h = ReLU(z₁) = **(0, 1)** (the first neuron is "dead" for this input)
3. z₂ = 1·0 − 1·1 + 0.5 = **−0.5**
4. ŷ = σ(−0.5) = 1 / (1 + e^0.5) = **0.378**

So the network says P(class 1) ≈ 38%. Lesson 2 will push the error back through exactly these numbers.

## 5. Why the nonlinearity is essential

Without f, two layers collapse into one: W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂) = W'x + b'. **Any depth of linear layers is still one linear layer** and still can't solve XOR. The activation is what makes depth useful.

## 6. Universal approximation theorem

An MLP with **one hidden layer** and a non-polynomial activation can approximate any continuous function on a bounded region **as closely as you like, given enough hidden units** (Cybenko 1989, Hornik 1991).

What it does **not** say (interviewers like this):
- It doesn't say how many units you need (can be exponential).
- It doesn't say gradient descent will *find* those weights.
- It doesn't say the result generalizes.

**Why go deep instead of wide?** Depth composes features (edges → shapes → objects; characters → subwords → phrases), and some functions need exponentially fewer units when built in many layers than in one.

## 7. Terms to have ready

| Term | Meaning |
|---|---|
| Parameters | weights + biases, learned by training |
| Hyperparameters | set by you: layers, width, LR, batch size, dropout |
| Logits | raw scores before softmax |
| Epoch | one pass over the training data |
| Batch / minibatch | the examples used for one update |
| Feed-forward | information flows input → output with no loops (vs RNNs) |

## 8. Connection to my project

- **The transformer's FFN is a 2-layer MLP**, applied to each token position on its own: fc1 512 → 2048, GELU, fc2 2048 → 512. Params: 512·2048 + 2048 + 2048·512 + 512 = **2,099,712** per block, about two-thirds of each block's 3.15M.
- Attention mixes information **across** tokens; the MLP processes each token **on its own**. Research on interpretability suggests a lot of factual "knowledge" is stored in the FFN weights.
- The final LM head is a linear layer 512 → 12,000 (tied to the embedding) giving logits, then softmax: exactly the "linear readout on learned features" from section 3.

## 9. Likely interview questions

1. **What does a single neuron compute?** A weighted sum plus bias, through an activation; geometrically a hyperplane decision.
2. **Why can't a perceptron learn XOR?** XOR isn't linearly separable, and a perceptron only draws one line.
3. **Why do we need nonlinear activations?** Stacked linear layers collapse into one linear map.
4. **Parameter count of a Linear(n, m)?** n·m + m.
5. **What does the universal approximation theorem guarantee, and what doesn't it?** Existence with enough width; not size, not trainability, not generalization.
6. **Why deep rather than wide?** Hierarchical features, exponential efficiency for compositional functions, works better in practice.
7. **Where is an MLP in a transformer?** The FFN sublayer in every block; ~2/3 of block params in my model.
8. **Bias term: why?** Shifts the decision boundary off the origin.

## 10. Self-check

1. Find perceptron weights for OR. (e.g. w = (1, 1), b = −0.5)
2. Count params of an MLP 784 → 256 → 10. (784·256 + 256 + 256·10 + 10 = 203,530)
3. In the worked forward pass, change b₁ to (2, −1). What is ŷ? (z₁ = (0.5, 1), h = (0.5, 1), z₂ = 0, ŷ = 0.5)
4. Show that two linear layers with no activation equal one linear layer.
