# Lesson 3: N-gram Language Models and Perplexity

## 1. What a language model is

A **language model (LM)** assigns a probability to a sequence of words, or equivalently predicts the next word given the previous ones.

By the **chain rule** of probability (exact, no assumptions):

P(w₁, w₂, …, wₙ) = P(w₁) × P(w₂ | w₁) × P(w₃ | w₁ w₂) × … × P(wₙ | w₁ … wₙ₋₁)

Problem: P(wₙ | entire history) can't be estimated by counting, because almost every long history is unique.

## 2. The Markov assumption

Assume the next word depends only on the last **n − 1** words:

- **Unigram (n=1):** P(wᵢ)
- **Bigram (n=2):** P(wᵢ | wᵢ₋₁)
- **Trigram (n=3):** P(wᵢ | wᵢ₋₂ wᵢ₋₁)

**Maximum likelihood estimate (MLE)** = just count:

P(wᵢ | wᵢ₋₁) = count(wᵢ₋₁ wᵢ) / count(wᵢ₋₁)

`<s>` and `</s>` mark sentence start and end, so the model learns which words start and end sentences.

## 3. Worked example: training a bigram LM

Corpus:
1. `<s> i like nlp </s>`
2. `<s> i like tea </s>`
3. `<s> you like nlp </s>`

**Bigram counts → probabilities:**

| Bigram | Count | Count of first word | P |
|---|---|---|---|
| `<s>` i | 2 | 3 | 2/3 |
| `<s>` you | 1 | 3 | 1/3 |
| i like | 2 | 2 | 1 |
| you like | 1 | 1 | 1 |
| like nlp | 2 | 3 | 2/3 |
| like tea | 1 | 3 | 1/3 |
| nlp `</s>` | 2 | 2 | 1 |
| tea `</s>` | 1 | 1 | 1 |

**Score a sentence:** P(`<s> you like tea </s>`) = P(you|`<s>`) × P(like|you) × P(tea|like) × P(`</s>`|tea) = 1/3 × 1 × 1/3 × 1 = **1/9**

In practice we **sum log-probabilities** instead of multiplying, because multiplying many small numbers underflows to 0.

## 4. Perplexity

**Definition:** for a test sequence of N predicted tokens,

PP = P(w₁ … w_N)^(−1/N) = exp( −(1/N) Σ log P(wᵢ | history) ) = exp(cross-entropy)

**Worked:** `<s> you like tea </s>` has N = 4 predictions (`<s>` is given, not predicted). PP = (1/9)^(−1/4) = 9^(1/4) = **1.73**

**Intuition: the "effective branching factor".** PP = 1.73 means that on average the model was as uncertain as if it were choosing uniformly among ~1.7 words at each step. Lower = better. A model that guesses uniformly over a vocab of V words has PP = V.

**Why the −1/N?** It normalizes by length (a geometric mean), so long and short test sets are comparable. Without it, longer texts always have lower probability.

**Link to my project:** my Telugu LM has PPL **42.67** and Nepali **30.83** (per subword token). That is like choosing among ~43 or ~31 equally likely tokens per step. But per-token PPL depends on the tokenizer: a tokenizer that makes more, smaller tokens gets lower PPL per token without being a better model. So across languages or tokenizers, compare **bits per character / byte** instead (my estimate: ~1.26 bits/char Telugu, ~1.16 Nepali).

## 4a. Perplexity in more depth

### Perplexity is computed from per-token losses

Take the same sentence `<s> you like tea </s>` and write down **−log P** (natural log) for each prediction:

| Prediction | P | −ln P (the "loss" for this token) |
|---|---|---|
| you given `<s>` | 1/3 | 1.099 |
| like given you | 1 | 0 |
| tea given like | 1/3 | 1.099 |
| `</s>` given tea | 1 | 0 |
| **Average** | | **0.549** |

PP = e^0.549 = **1.73**, the same answer as before. So:

**Perplexity = exp(average negative log-likelihood per token) = exp(cross-entropy loss)**

A token predicted with P = 1 costs 0 loss. A token predicted with P = 1/3 costs 1.099. A token predicted with P → 0 costs → ∞ (that's the zero problem in section 5).

### Reading perplexity values

| Value | Meaning |
|---|---|
| PP = 1 | Model is certain and always right (loss 0) |
| PP = k | As unsure as picking uniformly among k tokens each step |
| PP = V (vocab size) | Knows nothing, uniform guessing (loss = ln V) |

**My project:**
- An untrained Telugu model (vocab 12,000) should start near loss ln(12,000) = **9.39**, i.e. PP ≈ 12,000. If the first-step loss is far above that, something is wrong with initialization. This is a good sanity check to mention.
- Final Telugu PP 42.67 → loss ln(42.67) = **3.75 nats/token**. Nepali PP 30.83 → **3.43 nats/token**.

### Units: nats, bits, and per-character

- With natural log, loss is in **nats**. Divide by ln 2 (0.693) to get **bits**. Telugu: 3.75 / 0.693 = **5.42 bits per token**.
- Then **PP = 2^(bits per token)** = e^(nats per token). Same number.
- **Bits per character (BPC)** = total bits / total characters = bits per token / characters per token. Telugu: 5.42 / ~4.3 chars per token ≈ **1.26 BPC**.
- **Bits per byte (BPB)** = total bits / total UTF-8 bytes. Most Telugu/Devanagari characters are 3 bytes, so BPB ≈ BPC / ~3 for mostly-Indic text.

**Why BPC/BPB matters:** per-token PP depends on the tokenizer. If tokenizer A splits text into twice as many tokens as tokenizer B, each A-token is easier to predict (lower PP), but the model isn't better. Dividing by characters or bytes measures cost per unit of *text*, which every tokenizer shares. That's the fair cross-language comparison.

**Weak spot in my code (own it if asked):** `evaluate.py` computes BPB as bits per token / (average byte length of *vocabulary entries*), not total bits / total bytes of the validation text. So the reported BPB (0.318 / 0.307) is wrong. Bits per character (~1.26 Telugu, ~1.16 Nepali) is the number to quote.

### How perplexity is computed over a whole test set

1. Run the model over every token in the test set.
2. Sum −log P over **all tokens**, divide by the **total number of tokens**, then exponentiate.

It's a **token-weighted** average. Not the average of per-sentence perplexities: averaging PPs would let short, weird sentences dominate. My `evaluate.py` does it correctly: `total_loss += loss.item() * y.numel()`, then divides by total tokens, then `math.exp`. (My `train.py` validation averages per-batch losses, which is the same thing because every batch has the same number of tokens.)

### Caveats that come up in interviews

- **Only comparable with the same tokenizer/vocab and the same test set.**
- **Context length matters:** a transformer evaluated with longer context gets lower PP. My eval uses windows of up to 512 tokens. Tokens at the start of a window have little context and are harder to predict.
- **Low PP ≠ good generations.** PP measures how well the model predicts real text, not whether its samples are coherent, factual or non-repetitive. My models still had high greedy-repetition rates.
- **Suspiciously low PP → check for leakage** (my Nepali 23.46 → 30.83 after cross-source dedup).

---

## 4b. The loss we train with: cross-entropy

### From the model's output to a probability

At every position the transformer outputs a vector of **logits**, one raw score per vocab token (12,000 for Telugu). **Softmax** turns them into probabilities:

P(token k) = e^(z_k) / Σ_j e^(z_j)

### The loss for one position

**Cross-entropy loss = −log P(correct next token)**

Formally, cross-entropy between the true distribution y (one-hot: 1 for the correct token, 0 elsewhere) and the model's prediction p is H(y, p) = −Σ y_k log p_k. Because y is one-hot, only the correct token's term survives. That's why it's also called **negative log-likelihood (NLL)**.

### Worked example (tiny vocab of 4)

Vocab = [i, like, tea, nlp]. Model logits = [2.0, 0.5, 1.0, 0.1].

1. e^z = [7.389, 1.649, 2.718, 1.105], sum = 12.861
2. Softmax P = [0.575, 0.128, 0.211, 0.086]
3. If the correct next token is **tea**: loss = −ln(0.211) = **1.55**
4. If the correct token were **i**: loss = −ln(0.575) = **0.55**

Confident and right → small loss. Confident and wrong → big loss. Gradient descent raises the correct token's logit and lowers the others.

(Verified in Python.)

### Over a whole sequence: next-token prediction with shifted targets

For a chunk of tokens [t₁ … t₅₁₃], the input is x = [t₁ … t₅₁₂] and the target is y = [t₂ … t₅₁₃] (shifted by one). Every position predicts the token after it, so **one 512-token chunk gives 512 training examples at once**. The causal mask stops position i from seeing tokens after it. The loss is the average cross-entropy over all positions and all sequences in the batch.

This is **teacher forcing**: during training each position conditions on the *real* previous tokens, not on the model's own guesses.

**My code does exactly this:**
- `train/dataset.py`: `chunk = data[idx : idx + ctx_len + 1]`, `x = chunk[:-1]`, `y = chunk[1:]`
- `model/transformer.py`: `F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), ignore_index=-1)`, which flattens (batch × 512) positions into one big list and averages. `ignore_index=-1` skips padding or masked positions. That matters in SFT, where prompt tokens are masked so only the answer is trained.
- `train.py` logs `PPL = math.exp(val_loss)`: the direct link between the loss and the metric.

### Why cross-entropy (and not, say, MSE or accuracy)?

1. **It's maximum likelihood.** Minimizing average −log P = maximizing the probability of the training data. This is the same principle as counting in n-gram MLE, just with a neural network.
2. **It directly optimizes perplexity**, since PP = exp(loss).
3. **Good gradients.** Softmax + cross-entropy gives the gradient (p − y) with respect to the logits: simple and stable, and it stays large when the model is confidently wrong. MSE on probabilities gives tiny gradients exactly when the model is very wrong.
4. **Accuracy isn't differentiable**, and it ignores *how* confident the model was.

### Relation to the n-gram model

N-gram MLE counting gives exactly the probabilities that minimize cross-entropy on the training data for that model family. The neural LM minimizes the same loss by gradient descent, with a richer model and longer context. Same objective, different machinery.

### Useful extras

- **Label smoothing:** replace the one-hot target with 0.9 on the correct token and spread 0.1 over the rest. Common in machine translation, rarely used for LM pretraining (my code doesn't use it).
- **Train vs val loss gap:** train ≪ val means overfitting or memorization. With ~20 tokens per parameter and ~1 epoch, my runs mostly see each token once, so the gap is small.
- **Loss spikes / NaN:** usually LR too high or no warmup. I used warmup of 2,000 steps + cosine decay, plus gradient clipping to guard against this.

## 5. The zero-probability problem

Test: `<s> i like you </s>`. "like you" never appeared in training, so P(you | like) = 0, the whole sentence gets probability 0, and **PP = ∞**.

Any unseen bigram kills the whole sentence. With a 50K vocab there are 2.5 billion possible bigrams, and most never appear in any corpus. This is **data sparsity**, the central problem of n-gram models.

## 6. Smoothing

### Laplace (add-one)

Pretend every bigram was seen once more than it was:

P(wᵢ | wᵢ₋₁) = (count(wᵢ₋₁ wᵢ) + 1) / (count(wᵢ₋₁) + V)

V = number of word types that can be predicted. Here V = 6: {i, you, like, nlp, tea, `</s>`}.

**Unseen sentence** `<s> i like you </s>`:
- P(i|`<s>`) = (2+1)/(3+6) = 1/3
- P(like|i) = (2+1)/(2+6) = 3/8
- P(you|like) = (0+1)/(3+6) = 1/9 ← was 0
- P(`</s>`|you) = (0+1)/(1+6) = 1/7 ← was 0

Product = 1/504, PP = 504^(1/4) = **4.74** (finite now).

**But look at the seen sentence** `<s> you like tea </s>`: PP goes from **1.73 → 3.97** with Laplace. P(like|you) drops from 1 to 2/7, because add-one steals a lot of probability from seen events to give to unseen ones. With a real vocab of 50K, it steals far too much. That's why Laplace is a teaching tool, not used for real LMs. (All numbers verified in Python.)

### Add-k

Add k < 1 (e.g. 0.01) instead of 1. Less theft, but k must be tuned.

### Backoff and interpolation

Use lower-order n-grams when higher-order ones are missing or unreliable.
- **Backoff (Katz):** if the trigram count > 0, use it; otherwise back off to the bigram, then the unigram (with discounting so probabilities still sum to 1). **Stupid backoff** (Google, 2007) skips proper normalization and just multiplies by 0.4. Fine for huge data.
- **Interpolation:** always mix all orders: P = λ₃·P_tri + λ₂·P_bi + λ₁·P_uni, with λs summing to 1, tuned on held-out data.

### Kneser-Ney (the best classic method)

Two ideas:
1. **Absolute discounting:** subtract a fixed d ≈ 0.75 from every seen count and give the saved mass to lower orders.
2. **Continuation probability** for the lower-order model: instead of "how often does w appear?", ask "**in how many different contexts** does w appear?"

Classic example: "Francisco" is frequent, but almost always after "San". "glasses" is less frequent but follows many words (reading glasses, sun glasses, wine glasses…). In a new context like "I need new ___", plain unigram backoff favors "Francisco". Kneser-Ney correctly favors "glasses", because it appears after many different words.

Modified Kneser-Ney (Chen & Goodman) was the standard for n-gram LMs (e.g. KenLM) before neural LMs.

## 7. OOV words

A word never seen in training (e.g. "coffee") isn't in the vocab. Standard fix: replace rare training words with `<UNK>`, so the model learns a probability for "some unknown word". Note: PP with `<UNK>` isn't comparable across different vocabularies. A tiny vocab where everything is `<UNK>` gets a fake-low PP. Subword tokenizers (like my SentencePiece Unigram) remove most OOVs.

## 8. Why n-grams lost to neural LMs

| Issue | N-gram | Neural LM (e.g. my transformer) |
|---|---|---|
| Context | n − 1 words (usually ≤ 5) | Hundreds of tokens (my model: 512) |
| Generalization | "cat sat" teaches nothing about "dog sat" | Similar words get similar embeddings, so knowledge transfers |
| Sparsity | Needs smoothing hacks | Every context gets a smooth distribution |
| Size | Grows with distinct n-grams (huge tables) | Fixed parameters (my model: ~25M) |
| Training objective | Counting | Same idea (predict next token, minimize cross-entropy) but learned |

Key connection: **my transformer is trained with exactly the same objective**: maximize P(next token | context), i.e. minimize cross-entropy, and it's evaluated with the same perplexity. It just replaces the count table with a neural network and a much longer context.

## 9. Likely interview questions

1. **What is the Markov assumption?** The next word depends only on the previous n − 1 words. It makes estimation possible by counting, but loses long-range context.
2. **Define perplexity. Lower or higher is better?** exp of the average negative log-likelihood per token; lower is better. Interpretation: effective number of equally likely choices per step.
3. **Relation between perplexity and cross-entropy?** PP = exp(cross-entropy) with natural log, or 2^(cross-entropy) with log base 2. Training an LM by minimizing cross-entropy loss directly minimizes perplexity.
4. **Can you compare perplexity across models with different tokenizers?** No. Per-token PP depends on the number and kind of tokens. Use bits per character or byte. (A weak spot to own in my project.)
5. **Why smoothing? Why is Laplace bad?** Unseen n-grams give zero probability and infinite PP. Laplace moves too much mass to unseen events when the vocab is large.
6. **Explain Kneser-Ney in one line.** Discount seen counts and back off to a distribution based on how many distinct contexts a word follows, not raw frequency.
7. **Why sum log-probs?** Products of many small probabilities underflow; log turns products into sums.
8. **If a model has PP = 1, what does that mean? Is it good?** It's always certain and always right on that data. On a test set it would suggest leakage or memorization. On a held-out set, suspiciously low PP is a red flag (like my Nepali leakage case, where dedup raised PPL from 23.46 to 30.83).

9. **What loss do you train an LM with, and how does it relate to perplexity?** Token-level cross-entropy (NLL of the correct next token, averaged over positions). PP = exp(mean loss). My Telugu val loss 3.75 nats → PP 42.67.
10. **What loss should an untrained model have?** About ln(vocab size): 9.39 for a 12K vocab. A good sanity check.
11. **Why cross-entropy instead of MSE?** Maximum likelihood, directly minimizes PP, and softmax + CE gives the clean gradient p − y that stays strong when the model is confidently wrong.
12. **How do you compute PP over a test set?** Sum −log P over all tokens, divide by total tokens, exponentiate. Don't average per-sentence PPs.
13. **What does `ignore_index` do?** Excludes positions (padding, or prompt tokens in SFT) from the loss and the average.

## 10. Self-check

Using the unsmoothed bigram model above, compute the perplexity of `<s> i like nlp </s>`.
Answer: P = 2/3 × 1 × 2/3 × 1 = 4/9 → PP = (9/4)^(1/4) ≈ 1.22.
