# Lesson 4: Word Embeddings (word2vec, GloVe, FastText)

## 1. The problem: words as IDs know nothing about meaning

Bag of words and n-grams treat every word as a separate symbol. As a vector, that's **one-hot**: vocab of 50K → a 50K-long vector with a single 1.

- good = [0, 0, 1, 0, 0, …], great = [0, 0, 0, 1, 0, …]
- cosine(good, great) = **0**, exactly the same as cosine(good, keyboard).

So "the cat sat" teaches the model nothing about "the dog sat". Every word is learned from scratch. That's the sparsity problem from Lesson 3.

**Goal:** a short, dense vector per word (e.g. 100–300 numbers) where **similar words have similar vectors**.

## 2. The key idea: the distributional hypothesis

> "You shall know a word by the company it keeps." (J. R. Firth, 1957)

Words that appear in similar contexts have similar meanings.
- "I drank hot ___ this morning" → tea, coffee, chai
- tea and coffee share neighbours (drank, hot, cup, morning), so they should get similar vectors.

All methods below turn this idea into vectors. They differ in *how*.

## 3. Count-based approach (the older way, briefly)

1. Build a **co-occurrence matrix** X: rows = words, columns = context words, X[i][j] = how often word j appears within a window of word i.
2. Rows are already "meaning vectors", but huge and sparse. Reweight (e.g. **PPMI**, which down-weights common words like IDF does) and compress with **SVD** to ~300 dimensions. This is LSA-style.

Works, but SVD on a 50K × 50K matrix is expensive and hard to update. Word2vec took a *prediction* approach instead.

## 4. Word2vec (Mikolov et al., 2013)

### The task: a fake prediction problem

Train a tiny network to predict context words; the **weights** it learns are the embeddings. We don't care about the predictions themselves.

**Skip-gram:** given the center word, predict each surrounding word.
**CBOW (continuous bag of words):** given the surrounding words (averaged), predict the center word.

### Worked example: generating skip-gram training pairs

Sentence: "i drank hot tea today", window = 2.

| Center | Context words (±2) | Training pairs (center → context) |
|---|---|---|
| i | drank, hot | (i, drank), (i, hot) |
| drank | i, hot, tea | (drank, i), (drank, hot), (drank, tea) |
| hot | i, drank, tea, today | (hot, i), (hot, drank), (hot, tea), (hot, today) |
| tea | drank, hot, today | (tea, drank), (tea, hot), (tea, today) |
| today | hot, tea | (today, hot), (today, tea) |

No labels needed: raw text generates its own training data (**self-supervised**, the same idea as LM pretraining).

### The model

Two matrices, both V × d (d ≈ 100–300):
- **W_in**: the "center" vector v_w for each word. **This is the embedding we keep.**
- **W_out**: the "context" vector u_w for each word.

Score of a pair = dot product v_center · u_context. Turn scores into probabilities with softmax over the whole vocab:

P(context = o | center = c) = exp(v_c · u_o) / Σ_w exp(v_c · u_w)

**Problem:** the denominator sums over all V words (50K+) for *every* training pair. Too slow.

### The fix: negative sampling (SGNS)

Turn it into a binary question: **"is this a real (center, context) pair or a fake one?"**
- For each real pair, sample **k random "negative" words** (k = 5–20 for small data, 2–5 for large).
- Use the sigmoid σ(x) = 1 / (1 + e^(−x)) instead of softmax.

Loss for one real pair (c, o) with negatives n₁…n_k:

L = −log σ(v_c · u_o) − Σᵢ log σ(−v_c · u_nᵢ)

Push real pairs' dot products **up**, fake pairs' dot products **down**. Cost: k + 1 dot products instead of V.

**Worked (verified in Python):** center = tea.
- Real context "hot": dot = 2.0 → σ(2.0) = 0.881 → loss −ln 0.881 = **0.127** (good, already confident)
- Negative "keyboard": dot = −1.0 → σ(1.0) = 0.731 → loss **0.313**
- Negative "river": dot = 0.5 → σ(−0.5) = 0.378 → loss **0.974** (bad: model thinks "river" fits, so the gradient pushes "tea" and "river" apart)
- Total = **1.41**

**How negatives are sampled:** from unigram frequency raised to the **0.75** power. This samples rare words a bit more often than raw frequency would, so "the" doesn't dominate the negatives.

**Subsampling frequent words:** very common words ("the", "of") are randomly dropped from training text, since (tea, the) pairs teach little. Speeds training and improves rare-word vectors. Same spirit as IDF.

### Skip-gram vs CBOW

| | Skip-gram | CBOW |
|---|---|---|
| Predicts | context from center | center from averaged context |
| Speed | slower (one example per pair) | faster |
| Rare words | **better** (each occurrence gives several updates) | worse (averaging smooths them away) |
| Typical use | smaller data, rare words matter | large data, speed matters |

### Why does this produce meaningful vectors?

tea and coffee both need high dot products with the *same* context vectors (hot, drank, cup). The easiest way for training to achieve that is to make v_tea and v_coffee point in similar directions. Similar contexts → similar vectors. That's the distributional hypothesis, learned by gradient descent.

(Levy & Goldberg, 2014 showed SGNS is implicitly factorizing a shifted PMI co-occurrence matrix, so prediction-based and count-based methods are closely linked.)

## 5. Analogies: king − man + woman ≈ queen

Vector differences capture relations:
- v(king) − v(man) ≈ v(queen) − v(woman) (a "gender" direction)
- v(paris) − v(france) ≈ v(delhi) − v(india) (a "capital-of" direction)

To solve "man : king :: woman : ?", compute v(king) − v(man) + v(woman) and find the nearest word by cosine.

**Caveats (interviewers like these):**
- The input words (king, man, woman) are **excluded** from the search. Otherwise the nearest word is often "king" itself.
- Works well for some relations (capitals, plurals, gender), poorly for many others.
- Embeddings also absorb **social bias** from text (e.g. man : programmer :: woman : homemaker in Bolukbasi et al., 2016).

## 6. GloVe (Pennington et al., 2014): Global Vectors

Combines both worlds: uses **global co-occurrence counts** (like LSA) but trains with a loss on word vectors (like word2vec).

**Key insight: ratios of co-occurrence probabilities carry meaning.** From the GloVe paper:

| k | P(k \| ice) / P(k \| steam) |
|---|---|
| solid | large (~8.9) → related to ice, not steam |
| gas | small (~0.085) → related to steam |
| water | ~1 → related to both |
| fashion | ~1 → related to neither |

**Objective:** make the dot product predict the log co-occurrence count:

J = Σ f(X_ij) · (w_i · w̃_j + b_i + b̃_j − log X_ij)²

- X_ij = co-occurrence count of words i and j
- f(X_ij) = weighting function that caps very frequent pairs and ignores zeros

**word2vec vs GloVe:** word2vec streams local windows (predictive); GloVe first builds the full count matrix, then fits it (count-based + learned). Quality is similar in practice.

## 7. FastText (Bojanowski et al., 2017): subword embeddings

word2vec and GloVe give **one vector per whole word**. Problems:
1. **OOV:** a word never seen in training has no vector.
2. **Morphology is ignored:** "run", "running" and "runner" are learned separately.

FastText represents a word as the **sum of its character n-gram vectors** (n = 3–6) plus the whole word, with `<` and `>` marking boundaries.

"where" with n = 3: `<wh, whe, her, ere, re>` + `<where>`

- **OOV words get vectors** by summing their n-grams.
- **Words sharing pieces share information:** "running" and "runner" share `<ru, run, unn`.

**Why this matters for Telugu/Nepali:** agglutinative languages have huge numbers of rare word forms. ఇంటికి (to the house) and ఇంటిలో (in the house) share the n-grams for the stem ఇంటి, so FastText ties them together even if one is rare. Facebook released pretrained FastText vectors for 157 languages, including Telugu and Nepali. Your language-ID model (`lid.176.bin`) is also a FastText model, a text classifier built on the same n-gram idea.

## 8. Limitations of static embeddings

1. **One vector per word, whatever the context.** "bank" (river) and "bank" (money) get the same vector, a blend of both senses.
2. **Antonyms often end up close.** "good" and "bad" appear in the same contexts ("the movie was ___"), so their vectors are similar. Distributional similarity ≠ synonymy. This is the negation problem from Lessons 1–2 again.
3. **Bias** absorbed from the training text.
4. **No sentence meaning.** Averaging word vectors loses order and negation.

**The fix: contextual embeddings.** ELMo (BiLSTM), then BERT and GPT (transformers) give each token a different vector depending on the sentence. "bank" in "river bank" and "bank loan" gets different representations. Covered in Lessons 5–8.

## 9. Connection to my project

My transformer **has an embedding layer that is exactly this idea**, learned end-to-end:
- **Token embedding matrix:** 12,000 (Telugu vocab) × 512 (d_model) = **6.14M parameters, 24% of the model.** Row i is the vector for subword token i.
- It's not pretrained with word2vec. It's learned jointly with the rest of the network by the next-token cross-entropy loss. Same distributional principle: tokens used in similar contexts end up with similar vectors.
- **Input embeddings are static** (one row per token), the same as word2vec. They become **contextual** after passing through the 6 attention layers.
- **Weight tying:** input embedding and output layer share one matrix (Press & Wolf, 2017). This mirrors word2vec's W_in / W_out pair, except the two are tied into one. That saves 6.14M parameters, which matters in a 25M model.
- **Subword tokens vs FastText:** both handle OOV and morphology by working below the word level. FastText sums n-grams inside one vector; my SentencePiece model splits words into separate tokens.

## 10. Likely interview questions

1. **Why not one-hot vectors?** Huge, sparse, and every pair of words is equally (un)related: cosine = 0. No generalization between similar words.
2. **What is the distributional hypothesis?** Words in similar contexts have similar meanings. All embedding methods learn from context.
3. **Skip-gram vs CBOW?** Skip-gram predicts context from the center word; better for rare words, slower. CBOW predicts the center from averaged context; faster, better for frequent words.
4. **Why negative sampling?** Full softmax needs a sum over the whole vocab per pair. Negative sampling replaces it with k + 1 binary logistic problems.
5. **Why unigram^0.75 for negatives?** Flattens the distribution so rare words are sampled more often than their raw frequency, and very frequent words don't dominate.
6. **word2vec vs GloVe?** word2vec is predictive and trained on local windows; GloVe fits global log co-occurrence counts. Similar quality.
7. **How does FastText handle OOV words?** A word = sum of its character n-gram vectors, so unseen words can still be built from known n-grams. Great for morphologically rich languages.
8. **Limitations of static embeddings?** One vector per word (polysemy), antonyms close together, bias, no context. Fixed by contextual models like ELMo and BERT.
9. **How do you evaluate embeddings?** Intrinsic: word similarity (correlation with human ratings, e.g. SimLex, WordSim-353) and analogies. Extrinsic: accuracy on a downstream task when used as features.
10. **How does your transformer's embedding layer relate to word2vec?** Same idea (a lookup table of dense vectors learned from context), but trained end-to-end with the LM loss on subword tokens, tied with the output layer, then made contextual by attention.
11. **Which word vectors should you use: W_in, W_out, or both?** Usually W_in. Some use the average of both (GloVe adds w + w̃). With weight tying they're the same matrix.

## 11. Self-check

1. Write all skip-gram pairs with window 1 for "nenu tea taagaanu" ("I drank tea" in Telugu, romanized).
2. Why would FastText help more for Telugu than for English?

Answers: (1) (nenu, tea), (tea, nenu), (tea, taagaanu), (taagaanu, tea). (2) Telugu has far more word forms per stem (agglutination), so many forms are rare or unseen; shared character n-grams let rare forms borrow from the stem.
