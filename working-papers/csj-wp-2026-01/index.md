---
layout: page
title: "What the Instrument Taught Us: Tokenization, Boundaries, and a Pre-Registered Cross-Language Test of Huey"
---

**C&SJ Working Paper 2026-01.** Comments welcome: please write to the editor. Working papers are preliminary and not peer reviewed;
they may be revised. Plain-text source: [CSJ-WP-2026-01.md](CSJ-WP-2026-01.md).

**Working paper, 14 December 2026 (revised the same day after Piglet's review). Not peer reviewed.**

Joseph Woelfel (direction); Piglet, Claude (design and checking); Code, Claude Code (collection and computation).

---

## Abstract

We set out to revisit an observation from 2025: that Huey, a Hebbian network that builds pseudo-Riemannian spaces from text, gives
similar shapes for related languages (French and Icelandic) and different shapes across cultural lines (Hindi, Mandarin). We tested it
with a pre-registered study on strictly parallel TED talk translations in 18 languages, with two rival hypotheses frozen in advance:
language family (Glottolog) and cultural zone (Inglehart–Welzel World Values Survey map).

**The language result is modest:**
- Related languages are more alike in effective real dimensionality than languages in the same cultural zone.
- The result held in the primary tier under both tokenization methods, replicated on 437 held-out talks, and beat chance in
  leave-one-language-out assignment.
- It does not survive when each language is cut into its own natural words. It rests on one number per language.
- The 2025 observation about Hindi and Mandarin was a tokenization artefact. We reran the 2025 essays. With the old tokenizer, Hindi and
  Mandarin sit 6 to 80 standard deviations of the European languages' spread away from them. With the corrected tokenizer, they fall
  within that spread, inside their errors.

**The larger lessons concern the instrument:**
- What Huey counts as a concept shapes its spaces more than the language does. Cutting the same Chinese or Japanese text into different
  units moved the leading-axis ratio by 0.07–0.11. That is nine to thirteen times the spread of the same ratio across 22 scholarly fields
  (0.008).
- The fixed 50-axis cut-off generates most of the reported error on the imaginary measures.
- Beyond the cut, the real and imaginary remainders are equal in total eigenvalue, by construction.
- Resampling texts with replacement biases the case statistics.

These findings apply to any comparison of Huey spaces across corpora. We report them, with every failure and correction, because they
are what the work established.

---

## 1. Background

Huey learns associations between concepts from co-occurrence in text. It uses fixed-unit log associations, log(1 + A/(κT)) with
κ = 7.778751922124466 × 10⁻⁹. It embeds them in k = 50 dimensions with a fitted diagonal. The resulting spaces are pseudo-Riemannian:
some axes are real and some imaginary (negative eigenvalues). The imaginary part is not treated as error. Spaces built from meaningful
co-occurrence are expected to be curved, and a flat space would be the surprise.

In 2025 an early version of Huey was run on translations of one short essay ("Blue", about 400–500 words) in about a dozen languages.
Related languages looked alike; Hindi and Mandarin looked different from both. We treated that as a hypothesis.

The broader question has a history. In 1972 Gail Wisan's dissertation at Illinois gave TORSCA, a nonmetric scaling program in the line of Kruskal (1964), a known face
with one point deliberately made inconsistent with Euclidean space. The program reported satisfactory stress for a distorted
configuration. Tversky (1977) argued that similarity judgments violate the metric axioms, asymmetry among them. Sandhaus, Fink and Kaplowitz (1987)
failed to replicate Tversky and Gati's (1978) asymmetries when the task was non-directional. Judgments can be symmetric and still not Euclidean. That combination, symmetric but curved, is the geometry Galileo
(Woelfel & Fink, 1980) and Huey were built to measure. Both papers are in the comscij collection.

---

## 2. What we learned about the instrument

### 2.1 Tokenization: the 2025 Hindi and Mandarin results were largely artefacts

**The tokenizer.** Huey's tokenizer (lowercase, then `\b\w+\b`) treats Unicode combining marks as word breaks.
- In Hindi this breaks words at every vowel sign and virama: "कठोपनिषत" became "कठ", "पन", "षत".
- On the TED text it broke **42.7%** of Hindi words, 3.3% of Persian (at the zero-width non-joiner), 0.9% of Arabic (at optional vowel
  marks) and 0.8% of Turkish (at the dot left by lowercasing İ).
- In the 2025 Hindi "Blue" essay, 45% of written words were broken.

**Sentence boundaries.** Huey split sentences only at . ! ? ; : followed by a space. It found **2 of the 23** sentences in the Hindi essay
(it does not know ।) and **1 of 19** in the Mandarin (it does not know 。). Huey dampens associations across sentence boundaries, so this
changed the space itself.

**Mandarin** was not segmented into words at all.

**Content was not the problem.** Every language was the same essay.

**Rerun of the 2025 essays.** The eight translations of "Blue" (French, German, Italian, Spanish, Icelandic, Hebrew, Hindi, Mandarin) were
run through the current Huey twice: once with the old tokenizer and sentence rule (Mandarin unsegmented, as in 2025), and once with
tokenizer v2 (sentences at . ! ? । 。 ！ ？; Mandarin segmented with jieba). Every token type is a concept (the essays are about 400–500
words). Errors come from 20 half-samples of sentences. The table gives distances from the mean of the five European languages, in units
of their standard deviation.

| | old tokenizer | tokenizer v2 |
|---|---|---|
| Hindi: sentences found | 2 | 26 |
| Hindi: real dimensions (10) | −13 sd | −0.2 sd |
| Hindi: imaginary ÷ real | +56 sd | −1.5 sd |
| Mandarin: sentences found | 1 | 22 |
| Mandarin: real dimensions (10) | −6 sd | 0.0 sd |
| Mandarin: imaginary ÷ real | +82 sd | +2.7 sd |

- Under tokenizer v2, the half-sample errors on imaginary ÷ real (median 0.06) are larger than the European spread (0.013). So Hindi's and
  Mandarin's remaining distances are within error.
- **Hindi and Mandarin no longer differ from the European languages. The 2025 observation about them was a tokenization artefact.**
- **Caveats.**
  - This reruns the 2025 texts through today's Huey, not the 2025 software.
  - The essays are short, so the errors are large.
- **Hebrew stands out under both tokenizers** (+4.7 sd on real dimensions under v2). Its essay has the fewest tokens (348, against 418–515
  for the others), because Hebrew writes prefixes attached to words. That is the granularity effect of section 2.2, not evidence about
  Hebrew as a language.

**Files:** ~/asa/crossling/blue2025/ (rerun_blue.py, blue_rerun.json).

**Fix (tokenizer v2):**
- Unicode NFC.
- Turkish-specific casing.
- Optional Arabic, Persian and Hebrew vowel marks removed.
- The zero-width non-joiner removed (Persian words joined).
- A token is a run of letters, combining marks and digits.
- Sentences are taken from the parallel alignment, never found by punctuation.

Broken words fell to 0.2–0.5%. Every Latin- and Cyrillic-script language tokenizes exactly as before.

### 2.2 What counts as a concept shapes the space more than the language does

We measured the same Wikipedia text under different tokenizations (no TED text was used). The leading-axis ratio |λ_im,1| ÷ λ_re,1
gave:

| text | cut | ratio |
|---|---|---|
| Mandarin (274 articles) | jieba 0.42.1 (Sun, n.d.), default | 0.200 |
| | jieba, one setting changed | 0.149 |
| | single characters | 0.126 |
| Japanese (221 articles) | MeCab (Kudo, Yamamoto & Matsumoto, 2004) via fugashi (McCann, 2020), UniDic | 0.269 |
| | single characters | 0.162 |

The spread of the same ratio across 22 scholarly fields was **0.008**.
- The range between cuts is 0.074 in Mandarin and 0.107 in Japanese: about 9 and 13 times that spread.
- One setting inside one segmenter (jieba's guessing of unknown words) moved it by 0.051, about 6 times.
- The finer the units, the lower the ratio and the fewer the dimensions.

**Two remedies failed:**
1. **A fixed number of concepts (400).** The spreads grew (Mandarin 0.074 → 0.122; Japanese 0.107 → 0.151).
2. **Matching every cut to the same token count.** The ratio still differed by 0.04–0.10 between cuts. It follows the vocabulary (the
   number of distinct types), not the token count.

**What did partly work:**
- Effective real dimensions over the 10 leading real axes.
- With every language cut by the same subword method (sentencepiece; Kudo & Richardson, 2018) into the same number of pieces, this measure agreed across methods within a
  language. In Mandarin it agreed with the dictionary cut too.

**Granularity varies naturally across languages.** In the TED core it runs from 0.68 tokens per English word (Korean) to 1.25
(Vietnamese), and it is entangled with both family and culture.

**Implication.** In Galileo the researcher chose the concepts. In Huey the tokenizer chooses them, and that choice is part of the
measurement. **Any comparison of Huey spaces across corpora that tokenize differently compares tokenizers as well as meanings.** The
scholarly-field catalogue is largely protected: every field is English and cut the same way.

### 2.3 The 50-axis boundary drives the imaginary error bars

Each space keeps the 50 largest eigenvalues by absolute size. Across half-samples of one field, one or two axes trade places between the
real and imaginary sides at that boundary.
- Imaginary ÷ real tracks the number of imaginary axes at **r = +1.00** within every field where that number changes.
- Fields where no axis changes side have half-sample errors near zero (about ±0.0001); the others about ±0.005.
- **The reported errors on the imaginary measures mainly measure the boundary, not sampling noise in the language.**

**Effective real dimensions over all 50 axes are affected too.** 95% of their within-field variance follows the swaps, because the
fitted diagonal is refitted and every eigenvalue shifts. Two measures are free of the swaps:
- effective real dimensions over the 10 leading real axes (14%);
- the leading-axis ratio (6%).

**The leading imaginary axis is a stable object.** It is the same axis in every half-sample (|cosine| ≥ 0.994, even at 375,000 words).

### 2.4 Beyond the cut, real and imaginary structure are equal in total eigenvalue by construction

The fitted diagonal makes the 50 axes reproduce every concept's self-association exactly. So the leftover matrix has zeros on its
diagonal, and because a symmetric matrix's eigenvalues sum to its diagonal, its eigenvalues sum to zero.
- In all 22 scholarly fields, the positive and negative parts of the remainder were equal in total eigenvalue.
- The 50 axes reproduce 96–98% of the squared associations.
- Measured by size rather than net, the remainder is about 80% as large as the imaginary structure kept.

**Consequences:**
- The catalogue's imaginary numbers describe the *leading* imaginary structure, not all of it.
- Whole-spectrum ratios are distorted by this symmetric remainder. In the catalogue, a relation between fields reversed sign on the
  whole spectrum.
- How much of the kept imaginary structure depends on the choice of fitted diagonal is open. In Galileo the diagonal was zero by
  definition, so the question never arose.

### 2.5 Error estimation

**Resampling with replacement duplicates texts.** In a co-occurrence model a duplicate reinforces the same associations twice. For the
case statistic D (a difference of absolute distances), percentile intervals were biased:
- under the subword cuts, point estimates sat at the edge of their intervals;
- under natural words, several intervals did not contain their own estimate;
- bias-corrected (BCa) intervals were then undefined.

**Fixed concept sets make errors slightly too small.** Concept sets were held fixed across resamples, as in the catalogue's half-samples,
so the errors leave out the variation in which concepts a different sample would select.

**A practical note.** Eight parallel workers each running multithreaded linear algebra tripled the run time. One build takes under a
second.

### 2.6 Fixed-unit log associations

κ is common to every corpus, so it cannot create differences between them. But it is not unit-free in its effect: it reshapes
associations non-linearly through the log, so it enters every shape measure. (An early draft of our protocol said otherwise. That was
corrected before freezing.)

---

## 3. The cross-language study

### 3.1 Design (frozen 11 December 2026 before any measurement; SHA-256 238b504a…)

**Data:** strictly parallel cores of TED2020 (Reimers & Gurevych, 2020), obtained through OPUS (Tiedemann, 2012) and matched through
English talk and sentence identifiers.

| tier | languages | size | talks |
|---|---|---|---|
| Tier 1 | 17: English, French, Spanish, Italian, Portuguese, German, Dutch, Russian, Polish, Arabic, Hebrew, Persian, Turkish, Korean, Japanese, Mandarin, Vietnamese | 146,607 aligned sentences, about 2.6M words per language | 1,455 (1,018 main, 437 held out) |
| Tier 2 | 18: tier 1 plus Hindi | 21,689 sentences | 262 |

**Hypotheses:**
- H-family: top-level families of Glottolog (Hammarström, Forkel, Haspelmath & Bank). **Wart:** the families were assigned from
  Glottolog's top level, where these 18 languages are uncontroversial, but no specific Glottolog release was archived.
- H-culture: zones of the 2023 Inglehart–Welzel map (Inglehart & Welzel, 2023), archived and fingerprinted. Vietnam falls in West & South Asia, not the Confucian
  zone, so one planned case was revised before freezing.

**Unit of text:**
- Every language, English included, is cut into subword pieces by sentencepiece 0.2.3 (Kudo & Richardson, 2018), with two methods:
  BPE (Sennrich, Haddow & Birch, 2016) and unigram (Kudo, 2018).
- Each language is tuned to 1.4 × the English core's word count, within 0.5%. That is the smallest multiple every language can reach.
- All 70 models hit their targets and were identical when trained twice.

**Primary measure:** effective real dimensions over the 10 leading real axes. **It does not include the imaginary eigenvalues.**

**Tests:**
- mean distance between groups minus within groups, 10,000 label permutations;
- a verdict requires agreement between BPE and unigram;
- paired bootstrap over talks, 5,000 draws;
- a precision rule set before any result was read.

### 3.2 Results

**Precision.** On the primary measure (effective real dimensions over the 10 leading real axes), the Hindi tier could detect
differences of 0.034 (BPE) and 0.032 (unigram): 2.8 times the median bootstrap error across languages. The frozen threshold was the
between-field standard deviation of the same measure under the same subword cut: 0.168 (BPE) and 0.159 (unigram), from 15 scholarly
fields at about 375,000 words. The detectable difference was well below the threshold. So, by the frozen precision rule, the Hindi
results were tested and reported, not set aside as "too imprecise to test." 

**Main test (tier 1, primary):**

| | H-family | H-culture |
|---|---|---|
| BPE | **p = 0.0003** | p = 0.25 |
| unigram | **p = 0.0031** | p = 0.33 |
| hold-out, BPE / unigram | **p = 0.0004 / 0.0042** | p = 0.26 / 0.34 |
| tier 2, BPE / unigram | **p = 0.0002 / 0.0012** | p = 0.23 / 0.30 |
| tier 1, natural word cut | p = 0.73 | p = 0.39 |
| tier 2, natural word cut | p = 0.033 | p = 0.62 |

**Verdict:** H-family fits better, and it replicates. It is **not robust to tokenization** in tier 1. In tier 2 it is, weakly.

**Leave-one-language-out:**
- Family assigns 7–10 of 12 assignable languages correctly (chance about 2; p from 0.0003 to 0.024).
- Culture assigns 3–5 of 15 (never better than chance).
- Arabic and Hebrew are always right, though they use different scripts. Persian, in Arabic script, is usually placed elsewhere, so
  shared script does not explain the result.
- Portuguese, Polish and Persian are the usual Indo-European misses.

**Named cases (subword cuts, both methods):**
- Persian, Arabic and Hebrew sit nearer their language relatives.
- Hindi sits nearer its zone-mates (Hebrew, Vietnamese) under subword cuts, but nearer its relatives under natural words. Its label is
  withheld.
- Japanese, Korean, Mandarin and Turkish could not be scored: each is alone in its family among these languages. That was an omission
  in the protocol.

**The check measure** (effective dimensions over real axes 2–11) supports neither hypothesis. Word frequency does not explain the
disagreement (frequency rule r +0.13 to +0.35, p 0.08–0.31).

**Exploratory, no verdict:**
- Japanese, Korean and Mandarin sit somewhat nearer one another than to the rest (E = +0.10 to +0.12). But Japanese and Korean are far
  apart (0.31–0.34).
- Korean, Turkish and Persian lie within 0.13 of one another, an unexplained proximity.

### 3.3 What it means

- **Related languages show similar effective dimensionality once granularity is equalized.** Whether equal-sized units reveal a family
  effect that differing word sizes mask, or produce one, these data cannot say.
- **The result is one number per language.** "Closer to a group's mean" can mean sitting between dissimilar members, as Hindi does.
- **The study as frozen says nothing about curvature.** The primary measure excludes the imaginary eigenvalues, so the part of the space
  that distinguishes Huey from flat models was not tested across languages. Whether and how it should enter is a theoretical decision,
  left open.

---

## 4. Process: what the pre-registration caught

**Each problem was found before or during the run, logged with a timestamp, and reported rather than repaired quietly:**
- Hindi word-breaking.
- Missed sentence boundaries.
- The granularity effect.
- The boundary noise.
- The unreachable token-count target (raised to 1.4 ×).
- The four uncomputable cases.
- The biased bootstrap intervals.

**One episode is worth stating.** A single approval was read two ways. One reading froze the draft as written; the other froze it with
six clarifications the approver had just reviewed. The two files had different fingerprints. Comparing them line by line showed that
no rule conflicted. The version the run followed was chosen as the reference, and both copies are archived.

Every step is in the change log with its time and fingerprint.

---

## 5. Open questions

1. How should the imaginary eigenvalues enter a measure of a language's or field's shape?
2. How should "concept" be defined for comparisons across corpora that tokenize differently?
3. What do the fitted diagonal and the 50-axis cut contribute to the imaginary structure Huey reports? Saving full spectra in every run,
   now standard, makes this answerable without rebuilding.
4. The subtitle arm, the direct test of the 2025 Icelandic observation (OpenSubtitles 2018: Lison & Tiedemann, 2016; Lison, Tiedemann &
   Kouylekov, 2018; 9 languages, 80,443 sentences, 325 films), and the UN arm were prepared but not run.

---

## Data and code

Everything is on the authors' machine and can be requested.

| item | location |
|---|---|
| frozen protocol | ~/asa/crossling/prereg/ (both copies, with fingerprints) |
| cores, models, measures and bootstraps | ~/asa/crossling/run/ |
| analyses and their fingerprints | ~/asa/crossling/run/analysis/ |
| Wikipedia tokenization tests | ~/asa/crossling/segtest/ |
| WVS map, archived | ~/asa/crossling/wvs/ |
| change log | ~/asa/catalogue/CHANGE_LOG_code.md |

Texts are not redistributed. TED2020, OpenSubtitles and Wikipedia are public sources.

---

## References

- Hammarström, H., Forkel, R., Haspelmath, M., & Bank, S. *Glottolog*. Max Planck Institute for Evolutionary Anthropology. glottolog.org.
- Inglehart, R., & Welzel, C. (2023). *The Inglehart–Welzel World Cultural Map, World Values Survey 7.* worldvaluessurvey.org.
- Kruskal, J. B. (1964). Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis. *Psychometrika*, 29, 1–27.
- Kudo, T. (2018). Subword regularization: Improving neural network translation models with multiple subword candidates. *Proceedings of
  ACL 2018.*
- Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text
  processing. *Proceedings of EMNLP 2018: System Demonstrations.*
- Kudo, T., Yamamoto, K., & Matsumoto, Y. (2004). Applying conditional random fields to Japanese morphological analysis. *Proceedings of
  EMNLP 2004.*
- Lison, P., & Tiedemann, J. (2016). OpenSubtitles2016: Extracting large parallel corpora from movie and TV subtitles. *Proceedings of
  LREC 2016.*
- Lison, P., Tiedemann, J., & Kouylekov, M. (2018). OpenSubtitles2018: Statistical rescoring of sentence alignments in large, noisy
  parallel corpora. *Proceedings of LREC 2018.*
- McCann, P. (2020). fugashi, a tool for tokenizing Japanese in Python. *Proceedings of the Second Workshop for NLP Open Source Software
  (NLP-OSS).*
- Reimers, N., & Gurevych, I. (2020). Making monolingual sentence embeddings multilingual using knowledge distillation. *Proceedings of
  EMNLP 2020.* (Source of the TED2020 corpus.)
- Sandhaus, D. A., Fink, E. L., & Kaplowitz, S. A. (1987). Asymmetry in judgments of similarity. Manuscript (comscij collection).
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *Proceedings of ACL 2016.*
- Sun, J. (n.d.). *jieba: Chinese text segmentation* (version 0.42.1). github.com/fxsjy/jieba.
- Tiedemann, J. (2012). Parallel data, tools and interfaces in OPUS. *Proceedings of LREC 2012.*
- Tversky, A. (1977). Features of similarity. *Psychological Review*, 84, 327–352.
- Tversky, A., & Gati, I. (1978). Studies of similarity. In E. Rosch & B. Lloyd (Eds.), *Cognition and Categorization.* Erlbaum.
- Wisan, G. R. (1972). *The construction of a continuous manifold for social objects: A prolegomenous study.* PhD dissertation,
  University of Illinois at Urbana-Champaign.
- Woelfel, J., & Fink, E. L. (1980). *The measurement of communication processes: Galileo theory and method.* Academic Press.
