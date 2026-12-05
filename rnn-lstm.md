# Lesson 5: RNNs and LSTMs

## 1. The problem: models need memory

- **n-gram LMs** look back a fixed n − 1 words.
- **Bag of words / averaged embeddings** throw order away entirely.
- A simple feed-forward network needs a **fixed-size input**, but sentences have any length.

We want a model that reads a sequence **one token at a time, of any length**, and carries a **memory** of what it has read.

## 2. The vanilla RNN

At each step t, combine the new input with the previous memory:

**h_t = tanh(W_h · h_{t−1} + W_x · x_t + b)**
**y_t = softmax(W_y · h_t)** (e.g. next-word probabilities)

- x_t = embedding of the token at step t (Lesson 4)
- h_t = **hidden state**, the memory, a vector of e.g. 512 numbers
- **The same weights W_h, W_x, W_y are reused at every step** (weight sharing). That's why it handles any length.
- tanh squashes values into (−1, 1) so the memory doesn't blow up.

"Unrolling" = drawing the same cell once per time step: h₀ → h₁ → h₂ → … Each arrow uses the same weights.

### Worked example (1-number hidden state, verified in Python)

W_h = 0.5, W_x = 1.0, b = 0, h₀ = 0. Inputs x = [1, 0, 0, 0] (a "signal" at step 1, then nothing).

| t | x_t | h_t = tanh(0.5·h_{t−1} + x_t) |
|---|---|---|
| 1 | 1 | tanh(1.0) = **0.762** |
| 2 | 0 | tanh(0.381) = **0.363** |
| 3 | 0 | tanh(0.182) = **0.180** |
| 4 | 0 | tanh(0.090) = **0.090** |

The memory of the step-1 signal **fades fast**: by step 4 only ~12% remains. Long-range memory is the core weakness, and it shows up even more in training (section 4).

### RNN as a language model

At each step, h_t predicts the next token with softmax, trained with the **same cross-entropy loss** as in Lesson 3 and your transformer. Feed the true previous token at each step (teacher forcing). Unlike n-grams, the context is in principle unlimited, since h_t summarizes *everything* so far.

### Common RNN setups

| Setup | Example |
|---|---|
| Many-to-one | Sentiment: read the whole review, classify from the final h_T |
| Many-to-many (same length) | POS tagging / NER: one label per token |
| One-to-many | Image captioning: one image vector → sequence of words |
| Many-to-many (different lengths) | Translation: encoder-decoder (seq2seq, Lesson 6) |

## 3. Training: backpropagation through time (BPTT)

Unroll the network over the sequence, compute the loss at each step, and backpropagate through the unrolled graph. The gradient flowing from step t back to step k passes through every step in between, so it gets **multiplied** at each step by

∂h_t / ∂h_{t−1} = W_h · (1 − h_t²) (the tanh derivative)

**Truncated BPTT:** for long sequences, only backpropagate through the last ~100–200 steps to save memory.

## 4. Vanishing and exploding gradients

The gradient from step t to step k is a **product of (t − k) factors**:

- Factors < 1 → product shrinks **exponentially**: **vanishing**. 0.5^10 ≈ 0.001, 0.5^50 ≈ 10⁻¹⁵.
- Factors > 1 → product grows **exponentially**: **exploding**. 1.5^10 ≈ 58, 1.5^50 ≈ 6 × 10⁸.

In the worked example, the gradient from h₄ back to h₁ is 0.5·(1−0.363²) × 0.5·(1−0.180²) × 0.5·(1−0.090²) ≈ **0.10**, already down 90% in 3 steps. (With vectors, the size of W_h's largest eigenvalue plays the role of 0.5.)

**Consequences:**
- **Vanishing:** the model can't learn long-range dependencies. In "The **keys** to the old wooden cabinet in the hallway **are** missing", it must remember plural "keys" across 8 words to predict "are". The error signal from "are" barely reaches "keys". Vanilla RNNs in practice remember ~10 steps.
- **Exploding:** a huge update makes the loss spike or become NaN.

**Fixes:**
- Exploding → **gradient clipping**: if the gradient norm exceeds a threshold, rescale it. *My transformer uses `clip_grad_norm_(..., max_norm=1.0)`, the same fix, still standard today.*
- Vanishing → change the architecture: **LSTM / GRU** (below), and later residual connections and attention.

## 5. LSTM (Hochreiter & Schmidhuber, 1997)

### The idea: a separate memory lane with gates

The LSTM adds a **cell state c_t**, a "conveyor belt" of memory that runs through time, changed only by **addition and element-wise scaling** instead of being squashed through a weight matrix and tanh at every step. **Gates** (values 0–1 from a sigmoid) decide what to forget, what to write and what to output.

### The equations

At each step, from [h_{t−1}, x_t]:

| Gate | Formula | Role |
|---|---|---|
| Forget f_t | σ(W_f·[h_{t−1}, x_t] + b_f) | How much of the old memory to **keep** (1 = keep all) |
| Input i_t | σ(W_i·[h_{t−1}, x_t] + b_i) | How much new info to **write** |
| Candidate c̃_t | tanh(W_c·[h_{t−1}, x_t] + b_c) | **What** new info could be written |
| Output o_t | σ(W_o·[h_{t−1}, x_t] + b_o) | How much memory to **expose** as h_t |

**c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t** (keep some old + add some new)
**h_t = o_t ⊙ tanh(c_t)**

(⊙ = element-wise multiply)

### Worked step (one memory cell, verified)

Old memory c_{t−1} = 1.0 (e.g. "the subject is plural"). The gates say keep it (f = 0.9), write a little (i = 0.1, candidate c̃ = 0.8), half-expose it (o = 0.5).

- c_t = 0.9 × 1.0 + 0.1 × 0.8 = **0.98** (memory preserved)
- h_t = 0.5 × tanh(0.98) = **0.377**

### Why it fixes vanishing gradients

The gradient along the cell state from c_t to c_{t−1} is just **f_t** (plus smaller terms), with no repeated W_h matrix and no tanh squashing. If the forget gate learns f ≈ 1 for something worth remembering, the gradient passes through almost unchanged:
- 0.99^50 ≈ **0.61** survives, vs 0.5^50 ≈ 10⁻¹⁵ for the vanilla RNN.

This "constant error carousel" lets LSTMs learn dependencies over ~100s of steps. The same idea (an additive path for gradients) reappears as **residual connections** in transformers, *including my model: x + Attention(LN(x)), x + FFN(LN(x))*.

A common trick: initialize the forget-gate bias to ~1 so the LSTM starts by remembering.

### Parameter count

4 weight blocks (f, i, c̃, o), each (hidden) × (hidden + input), plus biases: **4 × (h·(h + x) + h)**. With h = x = 512: about **2.1M parameters per layer**, 4× a vanilla RNN of the same size.

## 6. GRU (Cho et al., 2014): a lighter LSTM

- Merges the cell and hidden state into one h_t.
- Two gates: **update z_t** (how much to replace the old state, which combines forget + input) and **reset r_t** (how much old state to use when computing the candidate).
- h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t
- ~25% fewer parameters (3 blocks vs 4), often similar accuracy, faster.

**LSTM vs GRU:** no consistent winner. GRU for speed and smaller data; LSTM is slightly more expressive.

## 7. Variants

- **Bidirectional RNN/LSTM:** one RNN reads left→right, another right→left; concatenate both hidden states at each position. Every token sees past *and* future. Great for tagging and classification (NER, POS). **Not usable for language modelling/generation**, since you can't look at the future you're predicting. Same reason BERT can't generate and GPT/my model use a causal mask.
- **Stacked (deep) RNNs:** the hidden states of layer 1 are the inputs to layer 2. Typically 2–4 layers.
- **ELMo (2018):** a 2-layer bidirectional LSTM LM whose hidden states give **contextual word embeddings** (fixing Lesson 4's "bank" problem). The step between word2vec and BERT.

## 7a. Deep dive: LSTM, GRU and ELMo

### LSTM intuition: a notebook plus three rules

The cell state c is a **notebook**. At every word the LSTM decides:
1. **Forget gate f:** what to **erase** from the notes
2. **Input gate i + candidate c̃:** what to **write**, and how strongly
3. **Output gate o:** what part of the notes is **relevant now** (exposed as h_t)

A vanilla RNN has no notebook: it rewrites its whole memory each step through W_h and tanh, so the memory fades.

**Where gate values come from:** each gate is a small learned layer over [h_{t−1}, x_t], e.g. f_t = σ(W_f·[h_{t−1}, x_t] + b_f), with its own weights. The sigmoid gives 0–1 (a dimmer switch). The candidate uses tanh (−1 to 1) because it's content, not a switch. Gates are **vectors** (512 values for a 512-dim cell), so the LSTM can keep slot 17 ("plural subject") while erasing slot 203 ("inside a quote").

### Trace: "The keys to the old cabinet are missing"

One memory slot tracking "subject is plural". Gate values are hand-set to show the behaviour; arithmetic verified in Python.

| Word | f (keep) | i (write) | c̃ (content) | c_t = f·c + i·c̃ |
|---|---|---|---|---|
| keys | 0 (reset) | 1 | +0.9 (plural) | **0.900** |
| to | 0.95 | 0.05 | 0 | 0.855 |
| the | 0.95 | 0.05 | 0 | 0.812 |
| old | 0.95 | 0.05 | 0 | 0.772 |
| cabinet | 0.95 | 0.1 | −0.5 (singular distractor) | 0.683 |

At "are": o = 1 → h = tanh(0.683) = **0.59**, still a strong "plural" signal, so the model predicts "are" not "is". About 76% of the signal survives 4 steps plus a distractor, vs 12% after 3 steps in the vanilla RNN example.

**Gradient:** ∂c_t/∂c_{t−1} ≈ f_t, so the gradient from "are" back to "keys" ≈ 0.95⁴ ≈ **0.81**. In a vanilla RNN it would be ≈ 0. Init trick: forget-gate bias ≈ 1, so f starts near σ(1) ≈ 0.73 and the LSTM remembers by default.

### GRU in depth

Merges c and h into one state and uses two gates:
- **Update gate z:** how much to **replace** the old state with new content
- **Reset gate r:** how much of the old state to **look at** when computing new content

1. h̃ = tanh(W·x_t + U·(r ⊙ h_{t−1}))
2. **h_t = (1 − z) ⊙ h_{t−1} + z ⊙ h̃**

**Worked step:** h_prev = 1.0, z = 0.1, h̃ = 0.2 → h = 0.9 × 1.0 + 0.1 × 0.2 = **0.92** (mostly kept).

| LSTM | GRU |
|---|---|
| Forget gate f | (1 − z) |
| Input gate i | z |
| Output gate o | none (whole state exposed) |
| Separate c and h | single h |

**Key difference:** LSTM's f and i are **independent**, so it can keep everything *and* write strongly. GRU's are **coupled**: keeping more means writing less. Less flexible, simpler. Reset gate r ≈ 0 makes the candidate ignore the past (useful at sentence or clause boundaries). 3 weight blocks vs 4 → ~25% fewer parameters. No consistent winner in comparisons (Chung et al., 2014; Jozefowicz et al., 2015).

### ELMo in depth

"Deep contextualized word representations" (Peters et al., 2018). **E**mbeddings from **L**anguage **Mo**dels.

**Problem solved:** static vectors give "bank" one vector everywhere. ELMo gives a different vector per occurrence, computed from the whole sentence.

**Architecture (bottom to top):**
1. **Character CNN** input: words built from characters, so no OOV and spelling similarity is shared (like FastText). This is layer 0, context-free.
2. **Forward LSTM LM** (2 layers): left→right, predicts the next word.
3. **Backward LSTM LM** (2 layers): right→left, predicts the previous word.
4. **Training:** both on a large corpus (~1B words), **losses added**. Shared character layer and softmax, separate LSTMs. Each direction is a normal LM, so neither sees its target.

**Getting the embedding** for word k: layer 0 = char-CNN vector; layers 1 and 2 = [forward h ; backward h] concatenated.

**ELMo_k = γ × (s₀·layer0 + s₁·layer1 + s₂·layer2)**, with softmax-normalized s and scale γ **learned per downstream task**.

Why mix layers? **Lower layers capture syntax** (good for POS), **higher layers capture meaning** (good for word-sense disambiguation). Each task picks its blend.

**Usage:** frozen **features**: compute ELMo vectors and feed them (often concatenated with GloVe) into your own task model (e.g. a BiLSTM-CRF for NER). Improved the state of the art on six benchmarks, including SQuAD, SNLI, NER and sentiment.

### ELMo vs BERT

| | ELMo (2018) | BERT (2018) |
|---|---|---|
| Network | Bidirectional LSTM | Transformer encoder |
| Bidirectionality | **Shallow**: two separate one-way LMs, concatenated at the end | **Deep**: every layer sees left and right jointly (masked LM) |
| Pretraining | Next word (fwd) + previous word (bwd) | Predict masked words |
| Downstream use | Frozen **features** | **Fine-tune** whole model |
| Speed | Sequential | Parallel |

**History:** word2vec/GloVe (static) → **ELMo** (contextual, LSTM, features) → GPT-1 (transformer decoder, fine-tuned) → BERT (transformer encoder, MLM, fine-tuned) → modern LLMs, including my decoder-only model.

**Link to my model:** its hidden states at each layer are contextual embeddings like ELMo's, but **one-directional** (causal mask, like ELMo's forward LM alone) because it must generate. The static input embedding table = layer 0; attention layers add context, like ELMo's LSTM layers on top of the char-CNN.

### Quick answers

- **What is ELMo?** Contextual embeddings from a 2-layer biLSTM LM with character inputs; each word's vector is a task-learned weighted sum of all layers.
- **Why "shallowly" bidirectional?** Forward and backward LMs are trained separately and only concatenated, so no layer sees both sides at once.
- **GRU vs LSTM in one line?** GRU merges cell and hidden state, with an update gate (coupled forget/input) and a reset gate. Fewer parameters, similar accuracy.

## 8. Why transformers replaced RNNs

| | RNN / LSTM | Transformer (my model) |
|---|---|---|
| Computation | **Sequential**: h_t needs h_{t−1}, so no parallelism across time | All positions computed **in parallel** (causal mask keeps it autoregressive in training) |
| Path between distant tokens | O(n) steps, so the signal decays | **O(1)**: attention connects any two positions directly |
| Memory | Everything squeezed into one fixed-size h_t | Can look back at every previous token's representation |
| Cost per layer | O(n · d²) | O(n² · d), quadratic in sequence length |
| Generation | O(1) state per step, cheap | Needs a KV cache that grows with context |

**Key interview point:** the main win is **parallel training on GPUs**, which allowed much bigger models and datasets. Long-range modelling is the second win. RNNs still have an advantage in **constant memory at inference**, which is why recent models (Mamba / state-space models, RWKV) revisit recurrent ideas.

## 9. Connection to my project

- My model is a transformer, but it shares the RNN-LM **objective** (next-token cross-entropy), **teacher forcing** (shifted targets in `dataset.py`) and **gradient clipping** (`max_norm=1.0`).
- My 512-token context is processed in parallel in one forward pass. An LSTM would need 512 sequential steps.
- Residual connections in my blocks play the role of the LSTM cell state: an additive path so gradients don't vanish through 6 layers.
- If asked "why not an LSTM for Telugu/Nepali?": parallel training (I had a single Kaggle T4 for ~512M tokens), better long-range use of context, and the transformer is the standard baseline for LM pretraining. An LSTM would be a reasonable *baseline* to compare against.

## 10. Likely interview questions

1. **What's the hidden state?** A fixed-size vector summarizing everything read so far, updated each step with shared weights.
2. **Why do RNNs suffer vanishing gradients?** BPTT multiplies a Jacobian (W_h × tanh′) once per time step. Repeated factors below 1 shrink the gradient exponentially, so early tokens get almost no learning signal.
3. **How do you fix exploding gradients?** Gradient norm clipping.
4. **How does an LSTM fix vanishing gradients?** The cell state is updated additively (c_t = f·c_{t−1} + i·c̃). The gradient along it is scaled by the forget gate, which can stay near 1, so it doesn't shrink exponentially.
5. **Explain the LSTM gates.** Forget = what to erase, input = how much to write, candidate = what to write, output = what to expose as h_t.
6. **LSTM vs GRU?** GRU has 2 gates and no separate cell state, so fewer parameters and faster. Accuracy is similar.
7. **Why can't you use a bidirectional LSTM for language modelling?** The backward direction sees future tokens, which is exactly what you're predicting, so it leaks the answer.
8. **Why did transformers replace RNNs?** Parallelism across sequence positions, and an O(1) path length between any two tokens via attention. The trade-off is O(n²) attention cost.
9. **What is teacher forcing, and what's its downside?** Feeding the true previous token during training. Downside: **exposure bias**, since at inference the model sees its own (possibly wrong) outputs, which it never trained on.
10. **How many parameters does an LSTM layer have?** 4 × (h·(h + x) + h).
11. **ELMo vs BERT?** ELMo: biLSTM, two separate directional LMs concatenated (shallow bidirectionality), used as frozen features. BERT: transformer with masked LM, deeply bidirectional, fine-tuned.
12. **Why does ELMo combine layers with learned weights?** Different layers hold different information (lower = syntax, higher = semantics); each task learns its own mix.

## 11. Self-check

1. With W_h = 0.5, W_x = 1, h₀ = 0, compute h₁ and h₂ for inputs [0, 1].
2. In an LSTM, what gate values make the cell copy its memory unchanged?

Answers: (1) h₁ = tanh(0) = 0; h₂ = tanh(0 + 1) = 0.762. (2) Forget f = 1 and input i = 0 → c_t = c_{t−1}.
