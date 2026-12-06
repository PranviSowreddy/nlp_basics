# DL Lesson 7: Normalization (BatchNorm, LayerNorm, RMSNorm)

## 1. The problem

Lesson 6 kept activations well-scaled **at initialization**. But weights change during training, so the scale of each layer's inputs drifts: a layer keeps having to adapt to a moving input distribution, activations can grow or shrink, and the LR that's safe for one layer is wrong for another.

**Normalization layers re-standardize activations on every forward pass**, during the whole of training, not just at step 0.

The common recipe (all variants):
1. Compute statistics (mean and/or spread) over **some set of numbers**.
2. Standardize: x̂ = (x − μ) / √(σ² + ε)
3. **Re-scale and shift with learned parameters**: y = γ · x̂ + β

The variants differ only in **which numbers the statistics are computed over**.

Why γ and β? Forcing every activation to mean 0, variance 1 might remove useful information. γ, β let the network undo the normalization if that's better (γ = σ, β = μ recovers the input). ε (e.g. 1e-5) avoids dividing by 0.

## 2. BatchNorm (Ioffe & Szegedy, 2015)

**Normalize each feature across the batch.**

Worked example (verified in PyTorch), batch of 4 examples, 2 features:
| example | feature 1 | feature 2 |
|---|---|---|
| 1 | 1 | 10 |
| 2 | 2 | 20 |
| 3 | 3 | 30 |
| 4 | 6 | 60 |

Feature 1: mean 3, variance 3.5 (std 1.87). Feature 2: mean 30, variance 350.
BN output (both columns identical): **(−1.07, −0.53, 0, 1.60)**. Each column now has mean 0, variance 1, whatever its original scale.

### Train vs eval: the big BatchNorm gotcha
- **Training**: use the current mini-batch's mean and variance.
- It also keeps **running averages**: running = 0.9 · running + 0.1 · batch_stat (PyTorch momentum 0.1). After this one batch: running mean = (0.3, 3.0).
- **Eval / inference**: use the running averages (a single test example has no batch to compute stats over).
- So you **must** call `model.eval()` before inference, otherwise outputs depend on what else is in the batch. A classic bug.

### Why it helped
- Allowed much higher learning rates and made deep CNNs train faster (the original paper: same accuracy in 14× fewer steps on ImageNet).
- Less sensitive to initialization.
- Mild **regularization**: each example's output depends on random batch-mates, a kind of noise.
- Original explanation was "reducing internal covariate shift"; later work (Santurkar et al., 2018) argues the main effect is a **smoother loss landscape**. Good to mention both.

### Where BatchNorm breaks
- **Small batches**: statistics from 2–4 examples are noisy (detection, segmentation, big models with tiny per-GPU batches).
- **Train/test mismatch** from the running averages.
- **Sequences of different lengths / padding**: per-position stats across a batch mix padding and real tokens.
- **Autoregressive LMs**: batch statistics leak information **between examples** in the batch, and generation runs one token at a time.
- Distributed training needs synchronized statistics across GPUs (SyncBN).

Used in: CNNs (ResNet: conv → BN → ReLU).

## 3. LayerNorm (Ba, Kiros & Hinton, 2016)

**Normalize each example (each token) across its own features.** No batch involved.

Worked example, one token vector x = (2, 4, 6, 8):
- mean = 5, variance = 5 (std 2.236)
- LN(x) = **(−1.34, −0.45, 0.45, 1.34)**, then γ·x̂ + β

Same 4 × 2 table as above, LayerNorm per row: every row becomes **(−1, +1)**. The difference from BN is the direction: BN normalizes **columns** (features across examples), LN normalizes **rows** (features within one example).

Properties:
- **Same computation in training and inference**: no running stats, no `eval()` gotcha.
- Works with **batch size 1** and any sequence length; each token is independent.
- **Scale invariant**: LN(3x) = LN(x) (verified). A layer whose weights grow 3× produces the same normalized output, which keeps training stable.
- Parameters: γ and β, one each per feature → **2d params** (1,024 for d = 512).

Why transformers use it: tokens in a sequence, variable lengths, padding, small per-device batches, and autoregressive generation one token at a time. All are fine for LN and bad for BN.

### LayerNorm from scratch (verified to match `nn.LayerNorm`)
```python
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))   # scale, init 1
        self.beta  = nn.Parameter(torch.zeros(d))  # shift, init 0
        self.eps = eps
    def forward(self, x):                          # x: (B, T, d)
        mean = x.mean(-1, keepdim=True)            # (B, T, 1): per token
        var  = x.var(-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta
```
- `dim=-1`: statistics over the **last** dimension (the d features of each token).
- `keepdim=True`: keeps shape (B, T, 1) so it broadcasts against (B, T, d).
- `unbiased=False`: divide by d, not d − 1 (what LayerNorm uses).

### Summary to remember: why LayerNorm instead of BatchNorm in transformers?

- **BatchNorm:** normalizes each feature across different examples in a batch. One sentence can affect another sentence's normalization.
- **LayerNorm:** normalizes each token across its own features. Every token is independent of other examples.

**Why LayerNorm wins:**
1. Doesn't mix information between sentences.
2. Works with batch size 1.
3. Works naturally during token-by-token text generation.
4. Uses the same computation during training and inference.
5. (Extra) Not disturbed by variable-length sequences and padding tokens.

**Remember:**
- BatchNorm → across examples (columns).
- LayerNorm → across features of each token (rows).

## 4. RMSNorm (Zhang & Sennrich, 2019): what modern LLMs use

**Skip the mean subtraction; only divide by the root-mean-square.**

RMS(x) = √(mean(x²) + ε), y = γ · x / RMS(x) (no β)

Same x = (2, 4, 6, 8): RMS = √30 = 5.48 → **(0.37, 0.73, 1.10, 1.46)**. Not centred, but scaled to RMS 1.

- About as good as LayerNorm in practice: re-scaling seems to be what matters, re-centring much less.
- Cheaper (no mean, no β), d params instead of 2d.
- Used by Llama, Mistral, Gemma, T5, and most current LLMs.

## 5. Other variants to recognize

| Norm | Statistics over | Used in |
|---|---|---|
| BatchNorm | each channel, across batch (+ spatial positions) | CNNs |
| LayerNorm | all features of one example/token | Transformers, RNNs |
| RMSNorm | same as LN, no mean | Modern LLMs |
| InstanceNorm | each channel of one image | Style transfer |
| GroupNorm | groups of channels of one image | Detection/segmentation with small batches |
| Weight norm / spectral norm | normalize the **weights**, not activations | GANs |

Picture an image tensor (N, C, H, W): BN averages over N, H, W for each C; LN over C, H, W for each N; InstanceNorm over H, W for each N and C; GroupNorm over (a group of C), H, W for each N.

## 6. Where to put the norm: pre-norm vs post-norm

(Also in Lesson 6.)
- **Post-norm** (original Transformer, BERT): x = LN(x + F(x)). Every LN sits **on** the residual path. Unstable when deep; needs careful warmup.
- **Pre-norm** (GPT-2 onward, **my model**): x = x + F(LN(x)). The residual path is clean; LN only conditions each sublayer's **input**. Needs a **final LN** before the output head, because the residual stream itself is never normalized.
- Variants: "sandwich" norm, QK-norm (normalize queries and keys before the dot product, used in some recent LLMs to stop attention logits growing).

## 7. Normalization and other parts of training

- **Biases before a norm are useless**: the norm subtracts the mean, cancelling any constant bias; β takes over (Lesson 1 doubt on bias).
- **No weight decay on γ, β** (Lesson 5): shrinking γ toward 0 would shrink the activations, not reduce overfitting. My `train.py` excludes all 1-D params, which includes them.
- **Init**: γ = 1, β = 0 so the layer starts as a pure standardization.
- **Dropout + BatchNorm** interact badly (variance shift between train and eval); usually avoid putting dropout right before BN.

## 8. Connection to my project

- **LayerNorm, pre-norm** (`transformer.py`): `ln1` before attention, `ln2` before the FFN in each block, plus `final_ln` before the LM head. That's 6 × 2 + 1 = **13 LayerNorms × 1,024 params = 13,312 params** (0.05% of the model).
- PyTorch `nn.LayerNorm(512)` default: ε = 1e-5, γ = 1, β = 0 (my init sets these explicitly).
- Why not BatchNorm: training batch is 32 sequences of 512 tokens, but generation runs on **one sequence**, token by token; BN would also mix information between sequences in the batch.
- What I'd change in a modern version: **RMSNorm** instead of LayerNorm (with SwiGLU, RoPE and no biases, the standard Llama recipe).

## 9. Likely interview questions

1. **What does BatchNorm do?** Standardizes each feature across the mini-batch, then applies learned γ, β.
2. **Why γ and β?** So the network can recover any scale/shift, including undoing the normalization.
3. **BatchNorm at train vs test time?** Batch statistics in training; running averages at test. Forgetting `model.eval()` is a classic bug.
4. **BatchNorm vs LayerNorm?** BN: across the batch, per feature. LN: across features, per example. LN is batch-independent and identical at train and test.
5. **Why do transformers use LayerNorm, not BatchNorm?** Variable-length sequences, padding, small batches, token-by-token generation, no leakage between examples.
6. **What is RMSNorm and why do LLMs use it?** LN without mean-centring or β; cheaper and just as good.
7. **Why does BatchNorm help training?** Higher LRs, less init sensitivity, smoother loss landscape, slight regularization.
8. **Pre-norm vs post-norm?** Pre-norm keeps a clean residual path and is more stable; needs a final LN.
9. **Should linear layers before BatchNorm have biases?** No: the mean subtraction cancels them.
10. **Why exclude LayerNorm parameters from weight decay?** Shrinking γ just shrinks activations.

## 10. Self-check

1. LayerNorm of (1, 1, 1, 1)? (Variance 0 → (x − μ) = 0 → output β = 0s; ε avoids division by 0)
2. LayerNorm of (10, 20, 30, 40) vs (1, 2, 3, 4)? (Identical: scale invariance → (−1.34, −0.45, 0.45, 1.34))
3. RMSNorm of (3, 4)? (RMS = √12.5 = 3.54 → (0.85, 1.13))
4. Params in one `nn.LayerNorm(768)`? (1,536)
5. You get different predictions for the same image depending on what else is in the batch. Likely cause? (BatchNorm still in training mode: call `model.eval()`)
