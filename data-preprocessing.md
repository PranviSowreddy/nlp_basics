# Data Preprocessing: NLP Fundamentals + My Telugu/Nepali LM Project

Interview notes from Lesson 1 of the NLP fundamentals thread, with the doubts I raised and the answers. Project facts come from my code in `lma_code_for_learning/` (`*/2_dataset_preprocessing/clean_corpus.py`, `nepali/2_dataset_preprocessing/build_final_corpus.py`, `*/4_tokenizer_training/train_tokenizer.py`).

---

## 1. Why preprocess at all

Models read integer IDs, not strings. Preprocessing turns messy raw text into a clean, consistent sequence of tokens. Every step trades **less noise** (variants share statistics) against **lost information** (case, tense, punctuation, negation can carry meaning).

- **Classic pipeline** (for count-based models such as TF-IDF + logistic regression): normalize → tokenize → remove stopwords → stem/lemmatize.
- **Modern pipeline** (for transformers, including my LMs): do **not** lowercase, remove stopwords or stem. Focus on **data quality**: Unicode normalization, dedup, language ID, junk filtering, then a subword tokenizer.

### Classic pipeline worked example

"The runners were running QUICKLY to the U.S. office!!"

1. Normalize: `the runners were running quickly to the u.s. office!!`
2. Tokenize: `[the, runners, were, running, quickly, to, the, u.s., office, !, !]`
3. Stopwords out: `[runners, running, quickly, u.s., office]`
4. Stem (Porter): `runner, run, quickli`; lemmatize: `were → be, running → run, quickly → quickly`

### Tokenization levels

| Level | "unhappiness" | Pros | Cons |
|---|---|---|---|
| Word | `[unhappiness]` | Short sequences | Huge vocab, OOV → `<UNK>` |
| Character | `[u,n,h,...]` | Tiny vocab, no OOV | Long sequences, weak units |
| Subword (BPE/WordPiece/Unigram) | `[un, happi, ness]` | No OOV, shares morphemes | Depends on training corpus |

---

## 2. Encoding and Unicode normalization

### Doubt: what does "fix encoding" mean?

Make every piece of text valid UTF-8 and in one standard form, so identical text always becomes identical tokens. Things that go wrong:

1. **Mojibake:** UTF-8 read as Latin-1, so "café" becomes `cafÃ©`. Fix by decoding correctly or with `ftfy`.
2. **Invalid bytes** from broken scrapes. Drop or replace them.
3. **Look-alikes:** curly vs straight quotes, non-breaking space, full-width `Ａ`.
4. **Same text, different code points.** Fixed by Unicode normalization (NFC).
5. **Invisible characters:** BOM, control characters, ZWJ/ZWNJ. Be careful: ZWJ/ZWNJ affect Indic rendering.

### Doubt: how does NFC work, and what is NFKC?

Normalization works on **code points**, not UTF-8 bytes. Decode, normalize, then re-encode. UTF-8 is an *encoding*; normalization chooses *which* code points to use.

Two kinds of sameness:
- **Canonical:** truly identical. `é` = U+00E9 or `e` + U+0301.
- **Compatibility:** same meaning, different formatting. `ﬁ` vs `fi`, `²` vs `2`, `Ａ` vs `A`, `①` vs `1`.

| Form | Does | `é` (2 cp) | `ﬁ` | `x²` |
|---|---|---|---|---|
| NFD | canonical decompose | `e`+`◌́` | `ﬁ` | `x²` |
| NFC | canonical decompose + recompose | `é` | `ﬁ` | `x²` |
| NFKD | compatibility decompose | `e`+`◌́` | `fi` | `x2` |
| NFKC | compatibility decompose + recompose | `é` | `fi` | `x2` |

How NFC works: fully decompose, sort combining marks into a standard order, recompose (except "composition exclusions").

Verified Indic examples:
- Telugu **కై**: ై (U+0C48) can also be typed as ె (U+0C46) + ౖ (U+0C56). NFC maps both to `క + U+0C48`.
- Devanagari **क़**: precomposed U+0958 becomes `क + ़` under NFC (a composition exclusion). NFC gives the *standard* form, not always the shortest.

Use **NFC** for storing and cleaning (lossless). **NFKC** for matching and tokenizers (lossy: `x²` → `x2`, `™` → `TM`).

### Doubt: why should we normalize?

If 600 copies of a word use one code-point sequence and 400 use another:
1. **Split statistics:** two weak words instead of one strong one, which hurts most in low-resource languages.
2. **Wasted vocab** slots and merges.
3. **Different token IDs for the same input** at inference, depending on the user's keyboard.
4. **Dedup misses** copies, so duplicates leak into training or across the train/test split.
5. **Matching and evaluation break:** string equality, exact match, BLEU.

**My project:** `clean_corpus.py` applies **NFC** (both languages). `train_tokenizer.py` calls SentencePiece without `normalization_rule_name`, so SentencePiece's default **`nmt_nfkc`** (NFKC + whitespace rules) is also applied. Precise answer: "NFC in cleaning, NFKC inside the tokenizer."

---

## 3. Stopwords and the vocabulary

### Doubt: if I drop frequent words, are they removed from the vocab?

Yes, as a side effect. Stopword removal happens to the **text**; the vocab is then built from what's left, so stopwords never get added.

Stopwords are usually a **fixed hand-made list** (the, is, of, not…), not literally "the most frequent words". Related but different:

| Technique | Removes | Based on |
|---|---|---|
| Stopword list (`stop_words="english"`) | the, a, is, not… | predefined list |
| `max_df=0.9` | words in >90% of docs | your corpus |
| `min_df` / vocab cap | very rare words | your corpus (become `<UNK>`) |

### Worked example

Corpus: D1 "the movie is good", D2 "the movie is not good", D3 "the plot is bad". Stopwords = {the, is, not}.

**Without removal:** vocab `[bad, good, is, movie, not, plot, the]` (7).

| | bad | good | is | movie | not | plot | the |
|---|---|---|---|---|---|---|---|
| D1 | 0 | 1 | 1 | 1 | 0 | 0 | 1 |
| D2 | 0 | 1 | 1 | 1 | 1 | 0 | 1 |
| D3 | 1 | 0 | 1 | 0 | 0 | 1 | 1 |

**With removal:** D1 "movie good", D2 "movie good", D3 "plot bad". Vocab `[bad, good, movie, plot]` (4).

| | bad | good | movie | plot |
|---|---|---|---|---|
| D1 | 0 | 1 | 1 | 0 |
| D2 | 0 | 1 | 1 | 0 |
| D3 | 1 | 0 | 0 | 1 |

D1 and D2 are now **identical**: negation is gone.

**Inference** on "the acting is not bad" gives "acting bad". `the/is/not` are deleted *before* lookup (on purpose). `acting` reaches lookup but is not in the vocab (OOV). The result `[1,0,0,0]` looks negative, which is wrong.

**My LMs remove nothing.** The most frequent words get their *own* tokens in the SentencePiece vocab. An LM must predict every token, including function words and case suffixes.

---

## 4. Why Indic scripts make each step harder

1. **Encoding:** one visible letter (akshara) is several code points. `క్ష` = క + ్ + ష = 3 code points, 9 bytes. `తెలుగు` = 6 code points, 18 bytes, vs `hello` = 5 bytes. Byte-level tokenizers pay about 3× more, which is one reason to train my own tokenizer.
2. **Tokenization:** Telugu is **agglutinative**. ఇల్లు (house), ఇంటికి (to the house), ఇంటిలో (in the house), ఇంట్లోనుంచి (from inside the house). Word vocab explodes, and **sandhi** changes sounds at joins. Naive char-splitting yields a lone virama or vowel sign. Subword (Unigram) learns stem + suffix pieces.
3. **Lowercasing:** no case in Telugu or Devanagari. It's a no-op, and you lose the capitalization cue for NER.
4. **Stopwords:** "to" and "in" are *suffixes* (-కి, -లో), not separate words.
5. **Stemming:** a verb has dozens to hundreds of forms; good stemmers and lemmatizers barely exist.
6. **Sentence splitting:** Nepali uses **।** (danda).
7. **Language ID:** Devanagari is shared by Nepali, Hindi, Marathi and Sanskrit, so Nepali scrapes contain Hindi. Code-mixing ("నేను office కి వెళ్తున్నా") and romanized text are common.
8. **Digits:** ౧౨౩ / १२३ vs 123.
9. **Low resource:** far less clean text and fewer tools.

---

## 5. My cleaning pipeline (what I actually ran)

Order in `clean_corpus.py`, per document:

| Step | Telugu | Nepali | Why |
|---|---|---|---|
| 1. Unicode NFC | yes | yes | same text → same tokens |
| 2. Exact dedup | Python `set` of normalized docs | same | remove identical copies |
| 3. Length filter | drop < 5 words | drop < 3 words (comment says 5) | remove fragments and menus |
| 4. Symbol ratio | drop if > 30% chars outside `a-zA-Z`, Telugu block, whitespace | > 45%, Devanagari block | remove tables, code, junk |
| 5. Language ID | fastText `lid.176.bin`, keep `__label__te` | keep `__label__ne` | keep monolingual |
| 6. Fuzzy dedup | MinHash LSH, threshold **0.8** | threshold **0.9** | remove near-duplicates |

Then for Nepali, `build_final_corpus.py` builds a MinHash LSH index (threshold **0.8**) over the manual corpus and checks every **Sangraha** doc against it, to dedup *across* sources. Note: the symbol regex counts digits and punctuation as "symbols" too.

**Cross-source leakage bug (good interview story):** at first the manual and Sangraha corpora weren't deduplicated against each other. The cross-source MinHash pass removed 62 exact and 3,166 near duplicates (0.35% of Sangraha docs). After retraining, Nepali PPL went 23.46 → 30.83. The earlier number was inflated by duplicated text across the train/test split, not by a better model.

---

## 6. MinHash and LSH in depth

### The problem

Exact dedup (hashing the whole doc) misses near-duplicates: the same news article with a different header, a changed date, or one edited sentence. We want docs whose **Jaccard similarity** is high:

`J(A, B) = |A ∩ B| / |A ∪ B|`, where A, B are the **sets of shingles** (features) of each doc.

Comparing every pair is O(N²). With ~1M docs that's ~5×10¹¹ comparisons, which is infeasible. MinHash makes each comparison cheap, and LSH avoids most comparisons entirely.

### Step 1: Shingling

Turn each doc into a set of features. Common choices: word n-grams (e.g. 5-word shingles) or character n-grams.

**My code** uses `text.split()`, so each word is one shingle (**word unigrams**), and MinHash treats them as a **set** (duplicates and order ignored).
- Pro: simple, fast, works across scripts.
- Con: ignores word order, so two different docs with the same vocabulary look identical. Long docs share many common words, which can push their Jaccard up. **Improvement to mention:** word 3- to 5-gram shingles are the more common choice in large LM data pipelines because they capture phrasing, not just vocabulary.

### Step 2: MinHash signature

Pick a random hash function h. For a set A, define `minhash(A) = min over x in A of h(x)`.

**Key fact:** `P[minhash(A) = minhash(B)] = J(A, B)`.

Why: consider all elements of A ∪ B. The one with the smallest hash is equally likely to be any of them. The two minhashes match exactly when that element is in A ∩ B. The probability of that is |A ∩ B| / |A ∪ B|.

Use **k = 128** hash functions (`num_perm=128` in my code), giving a 128-number **signature** per doc. Estimate `J ≈ (number of matching positions) / 128`. Standard error ≈ sqrt(J(1−J)/k), about 0.035 at J = 0.8.

**Tiny worked example** (k = 4 hash functions):
- A = {telugu, cinema, news, today}, B = {telugu, cinema, news, yesterday}
- True J = 3 / 5 = 0.6
- Signatures: A = [12, 7, 33, 4], B = [12, 7, 21, 4] → 3 of 4 match → estimate 0.75 (noisy with only 4; with 128 it gets close to 0.6)

Memory win: each doc becomes 128 integers, whatever its length.

### Step 3: LSH banding (avoid comparing all pairs)

Split the k-length signature into **b bands of r rows** (b × r ≤ k). Hash each band into a bucket. Two docs become **candidates** if *any* band matches exactly.

`P(candidate) = 1 − (1 − s^r)^b`, where s is the true Jaccard. This is an S-curve: below the threshold almost never a candidate, above it almost always.

`datasketch` picks b and r for the given threshold. I computed these with datasketch for 128 permutations:

| threshold | b × r | P at s=0.7 | s=0.8 | s=0.9 | s=0.95 |
|---|---|---|---|---|---|
| 0.8 (Telugu, Nepali cross-source) | 9 × 13 | 0.08 | **0.40** | 0.93 | ~1.0 |
| 0.9 (Nepali intra-manual) | 5 × 25 | ~0 | 0.02 | **0.31** | 0.80 |

**Nuance worth knowing:** the threshold is not a hard cutoff. Docs at *exactly* the threshold are caught only ~30–40% of the time. The S-curve's steep part sits a bit above it. Docs well above (0.95+) are almost always caught.

### Step 4: Query and insert (my streaming loop)

For each new doc: compute its MinHash, `lsh.query(m)`. If any candidate exists, drop the doc as a near-duplicate. Otherwise `lsh.insert(id, m)` and keep it. This is **streaming, first-seen-wins** dedup: the first copy is kept, later copies are dropped. Note my code drops on any LSH candidate without re-checking the estimated Jaccard, so a few false positives are possible, though rare given the S-curve.

### Why near-dedup matters for LMs

- Reduces **memorization** of repeated text.
- Prevents **train/test leakage**, which inflates perplexity results (my 23.46 → 30.83 story).
- Saves compute on repeated tokens, which is effectively more diverse data per token.

### Likely MinHash questions

1. **Why MinHash and not exact hashing?** Exact hashing only catches byte-identical docs. MinHash estimates Jaccard, so it catches near-duplicates.
2. **Why does P(minhash match) equal Jaccard?** The min-hash element of A ∪ B is uniformly random; they match if and only if it is in A ∩ B.
3. **What do num_perm and threshold control?** More permutations give a more accurate Jaccard estimate but more memory and time. The threshold sets the band and row split, which shifts the S-curve.
4. **Complexity?** Roughly O(N × k) to compute signatures, plus near-linear bucket lookups, instead of O(N²) pair comparisons.
5. **Weakness of your setup?** Word-unigram shingles ignore order; n-gram shingles are better. The threshold is soft (~40% recall at exactly 0.8). It's first-seen-wins, so the choice of which copy to keep is arbitrary.
6. **Alternatives?** SimHash (cosine-style, used by Google for web pages), suffix-array exact-substring dedup (Lee et al., 2022) for repeated spans *inside* docs, and embedding-based semantic dedup (SemDeDup).

---

## 7. Interview one-liners

- **Preprocessing for my LMs:** "NFC normalization, exact dedup, length and symbol-ratio filters, fastText language ID, then MinHash-LSH near-dedup within and across sources. No lowercasing, stopword removal or stemming, because a language model needs the full text and SentencePiece handles subwords."
- **Normalization:** "Unicode allows several code-point sequences for the same visible text. Normalizing makes them identical, so the same word gets the same tokens. That matters most in low-resource Indic languages."
- **Stopwords:** "They shrink the feature space for TF-IDF, but can destroy meaning like negation. Neural models keep them."
- **Indic difficulty:** "Multi-code-point aksharas, agglutinative morphology, no casing, shared scripts, code-mixing and scarce data. That's why I trained my own Unigram tokenizer."
- **MinHash:** "MinHash turns each doc into a 128-number signature whose match rate estimates Jaccard similarity. LSH banding finds candidate pairs without O(N²) comparisons. Cross-source dedup removed ~3.2K near-duplicates and showed my earlier Nepali perplexity was inflated by leakage."
