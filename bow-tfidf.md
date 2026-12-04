# Lesson 2: Bag of Words, TF-IDF and Cosine Similarity

Before embeddings, the standard way to turn a document into numbers was to **count words**. Each document becomes a vector with one dimension per vocab word. This is still a strong baseline for classification and search, and it's what BM25 (the ranking function behind Elasticsearch) is built on.

Running example (the same three reviews as Lesson 1, this time **without** stopword removal):
- D1: "the movie is good"
- D2: "the movie is not good"
- D3: "the plot is bad"

Vocab (7): `[bad, good, is, movie, not, plot, the]`

---

## Part 1: Bag of words (BoW)

Count each vocab word in each doc. Order is thrown away: it's a "bag".

| | bad | good | is | movie | not | plot | the |
|---|---|---|---|---|---|---|---|
| D1 | 0 | 1 | 1 | 1 | 0 | 0 | 1 |
| D2 | 0 | 1 | 1 | 1 | 1 | 0 | 1 |
| D3 | 1 | 0 | 1 | 0 | 0 | 1 | 1 |

**Problems:**
1. **Common words dominate.** "the" and "is" count as much as "good" or "bad", but carry no information.
2. **Order is lost.** "dog bites man" = "man bites dog".
3. **Sparse and huge.** A real vocab is 50K+ dimensions, almost all zeros.
4. **No notion of meaning.** "good" and "great" are as different as "good" and "plot".

---

## Part 2: TF-IDF (fixes problem 1)

**Intuition:** a word matters to a document if it's **frequent in that doc** (TF) but **rare across the corpus** (IDF).

- **TF(w, d)** = count of w in d (or count / doc length)
- **IDF(w)** = log(N / df(w)), where N = number of docs and df(w) = number of docs containing w
- **TF-IDF** = TF × IDF

### Compute IDF (N = 3, natural log)

| word | df | IDF = ln(3/df) |
|---|---|---|
| the, is | 3 | ln(1) = **0** |
| good, movie | 2 | ln(1.5) = **0.405** |
| bad, not, plot | 1 | ln(3) = **1.099** |

"the" and "is" appear in every doc, so their IDF is 0 and they **vanish automatically**. No stopword list needed, the corpus decides. **"not" gets the highest weight** because it's rare. Compare with stopword removal, which deleted it.

### TF-IDF matrix (TF = raw count)

| | bad | good | is | movie | not | plot | the |
|---|---|---|---|---|---|---|---|
| D1 | 0 | 0.405 | 0 | 0.405 | 0 | 0 | 0 |
| D2 | 0 | 0.405 | 0 | 0.405 | **1.099** | 0 | 0 |
| D3 | 1.099 | 0 | 0 | 0 | 0 | 1.099 | 0 |

---

## Part 3: Cosine similarity (comparing documents)

cos(A, B) = (A · B) / (‖A‖ × ‖B‖), the angle between vectors. It ranges from 0 (nothing shared) to 1 (same direction). We use the angle and not the distance so that **document length doesn't matter**: a review copied twice has the same direction.

### Worked: D1 vs D2 with TF-IDF

- A · B = 0.405×0.405 + 0.405×0.405 = 0.329
- ‖D1‖ = √(0.405² + 0.405²) = 0.573
- ‖D2‖ = √(0.405² + 0.405² + 1.099²) = 1.240
- cos = 0.329 / (0.573 × 1.240) = **0.463**

### All pairs (verified in Python)

| Pair | BoW cosine | TF-IDF cosine |
|---|---|---|
| D1 vs D2 (good vs not good) | 0.894 | **0.463** |
| D1 vs D3 (movie good vs plot bad) | 0.500 | **0.0** |
| D2 vs D3 | 0.447 | **0.0** |

**Reading it:** with BoW, D1 and D3 look 50% similar purely because both contain "the" and "is". TF-IDF removes that fake overlap (0.0). It also pushes D1 and D2 apart, because the one difference, "not", is a high-weight word.

**Remaining limitation:** TF-IDF only knows "not" is *rare*, not that it *flips* "good". It can't tell that "great" ≈ "good". Embeddings (Lesson 4) and context models fix this.

---

## Practical variants (good to name in interviews)

- **scikit-learn's default IDF** is smoothed: ln((1+N)/(1+df)) + 1. It never reaches 0, so "the" gets 1.0 instead of 0. Rows are then **L2-normalized**, so a dot product equals cosine.
- **Sublinear TF:** 1 + log(tf), so a word appearing 50 times isn't treated as 50× more important.
- **n-grams:** add bigrams like "not good" as features. That partially fixes order and negation.
- **BM25:** TF-IDF with TF saturation and document-length normalization. Still the standard first-stage retriever, and the "sparse" side of hybrid search in RAG.

---

## Where it connects to my project

- **Telugu/Nepali:** word-level TF-IDF suffers from agglutination. ఇంటికి (to the house) and ఇంటిలో (in the house) are different features even though both are "house". Character n-grams or subword-token TF-IDF work better for these languages.
- **MinHash dedup** is closely related: Jaccard over word sets is like a binary bag of words, with the same "ignores order" weakness.

---

## Likely interview questions

1. **Why does IDF use a log?** Without it, a word in 1 of 1M docs would get weight 1,000,000 vs 1 for a common word. The log compresses the scale so rare words matter more without dominating.
2. **Why cosine and not Euclidean distance?** Euclidean distance grows with document length. Cosine compares direction, so a long and a short doc on the same topic still match.
3. **TF-IDF vs stopword removal?** Stopword removal uses a fixed list and can delete meaningful words like "not". IDF learns from the corpus which words are uninformative and down-weights them smoothly.
4. **Limitations of BoW/TF-IDF?** No word order, no semantics (synonyms are unrelated), sparse high-dimensional vectors, and OOV words at test time are ignored.
5. **When would you still use TF-IDF today?** Small data, need for speed or interpretability, strong baselines, keyword-heavy search, and as the sparse half of hybrid RAG retrieval (BM25 + dense embeddings).
6. **What's the dimensionality of a TF-IDF vector?** Vocab size, which is often tens of thousands, and very sparse. Stored as sparse matrices.

---

## Self-check

Add D4 = "the movie is great". What is its TF-IDF cosine with D1?
Hint: recompute IDF with N = 4 first. "great" is new, so it shares nothing with "good".
