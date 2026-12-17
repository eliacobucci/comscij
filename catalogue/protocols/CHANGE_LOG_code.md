
## 2026-12-11 06:11 EST Predictions for the sealed nine logged, before the seal is opened
- File: sealed/PREDICTIONS_sealed_nine_2026-12-11.md (Piglet's NOTE ..._2026-12-11-2.md, received 06:10:20), approved by Joe 11 Dec 2026, 06:08 ET.
- SHA-256: c34f95d89270a7fcb7f36a8e9f53dcd62b96b1a614755305b44e258783b20359
- Erratum, logged before opening and changing no prediction: the discovery-half mean of imaginary ÷ real, the baseline in P3(b), is 0.179
  (computed from the 13 discovery entries; the table's rounded values give the same). The frozen text says 0.177. P3(b) will be reported against
  both: 0.177 as frozen and 0.179 as computed. The frozen line's slope (−0.0219) agrees with a refit (−0.0218) to rounding.
- Discovery-only check, run before opening (astronomy subsampled to 2, 5, 10M words, 10 draws each): imaginary ÷ real 0.1506, 0.1515, 0.1517
  (full 20.6M: 0.1513), so no instrument size effect on the ratio within astronomy. Effective real dimensions 6.34, 6.11, 6.03 (full 5.98), so a
  small instrument size effect on that measure. File: discovery/astro_size_check.json.

## 2026-12-11 06:11 EST Seal opened
- All 108 sealed files rechecked against sealed/SEALED_2026-12-09.sha256: 108 OK. Manifest SHA-256 8d68141293133cbe4fc564e64f4dda737acbbb84dedb653a5d65f7ef44bb4cc2 unchanged.

## 2026-12-11 06:11 EST Confirmation test of P1-P4, run once, as frozen
- Results: sealed/CONFIRMATION_RESULTS_2026-12-11.txt and .json (sha256 c56e3f2406669395ba02646eb6e420baa6b6cb6f71ffac86b6a62d0bf8e630b2).
- By the frozen rule (a prediction counts as confirmed only if it passes on the eight without communication):
  P1 CONFIRMED (r = -0.976 on nine, -0.976 on eight; partial for size -0.98). P2 CONFIRMED (+0.937 / +0.927).
  P3a NOT CONFIRMED (passes on nine, -0.612; fails on eight, -0.580 against -0.621). P3b CONFIRMED on both, against both baselines.
  P4a NOT CONFIRMED (U = 17 of 20 against 18; 12 of 15 against 14). P4b: no gap on residuals (11/20, 6/15), but its reading depended on P4a passing.

## 2026-12-11 06:16 EST Nine entries unsealed on the draft site (Joe's approval)
- Draft artifact version 13: full tables, motion, ReadMe, CSVs and 3-D plots for the nine. Entry files in entries/ are unchanged and still match SEALED_2026-12-09.sha256.

## 2026-12-11 06:58 EST Checks on P1 after unsealing (no verdict changed)
- Shuffled text, within-field half-samples, k = 100 and size-threshold cut-offs, decomposition. Files: confirmation/ (spectra/, spectra_k100/, halves/, *_results.json, k_robustness.json).
- Found: half-sample errors on the imaginary measures are dominated by axes crossing the k = 50 boundary. Note: ~/Downloads/NOTE_from_Code_P1_arithmetic_check_2026-12-11.md

## 2026-12-11 08:34 EST Piglet's five changes to the Results; two more checks after unsealing
- Sign-stability rule (confirmation/signstab_beyond50.py): no axis failed in any field, because best-match pairing ignores match quality (boundary axes median |cos| 0.44).
- Whole-spectrum decomposition (confirmation/tail_shuffled.py): the eigenvalues beyond the 50th sum to zero in every field (fitted diagonal makes the residual trace-free); the whole-spectrum P1 sign flip (+0.24) is that construction.
- Draft v2: ~/Downloads/DRAFT_Results_section_from_Code_2026-12-11.md

## 2026-12-11 12:20 EST ReadMes v1.1: two warts on the imaginary measures (Joe's approval)
- All 24 ReadMes and format/make_entry.py: wart on the e_ columns (50-axis boundary swaps) and wart on what the cut leaves out (symmetric remainder). History line added. No number or CSV changed; all 24 pass check_entry.py.
- The nine confirmation ReadMes therefore no longer match SEALED_2026-12-09.sha256 (99 of 108 files match; the 9 differences are these ReadMes). The seal was opened and verified at 108/108 earlier today, before this change. New ReadMe fingerprints: entries/READMES_v1.1_2026-12-11.sha256.

## 2026-12-11 12:31 EST Cross-language primary measures tested on catalogue fields (before any language is measured)
- confirmation/tiers/, tier_errors.py; note ~/Downloads/NOTE_from_Code_crossling_primary_measures_2026-12-11.md. Eff. real dims over all 50 fails the swap test (95%); proposed replacement: 10 leading real axes.

## 2026-12-11 12:55 EST Results signed off by Piglet (v4); ReadMe wart extended to eff_dims_re (checked, 95%)
- ReadMe fingerprints regenerated: entries/READMES_v1.1_2026-12-11.sha256. No number changed.

## 2026-12-11 20:36 EST Cross-language pre-registration FROZEN (Joe's approval), before any shape is measured on TED, subtitle or UN text
- ~/asa/crossling/prereg/PREREG_crosslanguage_shapes_FROZEN_2026-12-11.md: Piglet's final draft plus six amendments from Code's review, listed in the file; Piglet's draft archived unchanged beside it. Fingerprints: ~/asa/crossling/prereg/PREREG_FROZEN_2026-12-11.sha256.

## 2026-12-13 06:23 EST Cross-language: precision figures (protocol section 8), logged BEFORE any test result is examined
- From the real paired bootstraps (5,000 draws), primary measure, median error across languages x 2.8:
  tier 1 main: BPE 0.0094, unigram 0.0099. Hindi tier: BPE 0.0340 (threshold 0.168), unigram 0.0320 (threshold 0.159): both PASS; Hindi results will be tested.
- Largest single-language error in every case: Persian. File analysis/precision_2026-12-13.json (fingerprints in analysis/PRECISION_2026-12-13.sha256).
- Status of stages: tier 1 main and tier 2 subword complete; tier 1 hold-out and natural cut still running.

## 2026-12-13 06:24 EST Cross-language: primary tests run (after precision was logged)
- analysis/tests_2026-12-13.json (fingerprints in analysis/TESTS_2026-12-13.sha256). Tier 1 (primary): H-family passes under BPE (p 0.0003) and unigram (p 0.0031); H-culture fails under both (p 0.25, 0.33). Verdict: family fits better, under both methods. Tier 2 the same.
- Disagreement cases: Hindi (tier 2) closer to its zone-mates under both methods (culture); Persian, Arabic, Hebrew closer to their family-mates under both.
- NOTICED AT ANALYSIS, logged before interpretation: the case statistic is undefined for Japanese, Korean, Mandarin and Turkish, which have no family-mates among the languages (singleton families). The frozen protocol did not anticipate this. They are reported as "not computable"; no substitute statistic was invented.
- Wart: percentile intervals of the case statistic (a difference of absolute distances) are biased under the bootstrap; several point values sit near the end of their interval. No case's verdict is near zero.

## 2026-12-13 06:54 EST Fingerprint query from Piglet (13 Dec): investigation, step 1
- Piglet holds a frozen copy with SHA-256 534f1809c57b608cfc7ae0a83c85186ecbf706876a4a9292f6c3b33fce00053a. Every copy on this Mac (~/asa/crossling/prereg/ and ~/Downloads/, both written 11 Dec 20:36:11) has 238b504afb6000758a656d0ba0ad93ad1aa06c72a4900649e3335f72c300acc0, the fingerprint logged at freezing.
- The file passed to Piglet left the Mac after freezing. Simple transformations of the Mac copy (CRLF line endings, added or removed final newline, byte-order mark, NFD) do not produce 534f1809; the difference is elsewhere. Piglet's copy is needed for a line-by-line diff. No result is interpreted until this is settled.

## 2026-12-13 06:56 EST Fingerprint query, step 2: resolved (what differs, and why)
- Piglet's copy received (archived as ~/asa/crossling/prereg/piglet_frozen_copy_534f1809.md, SHA-256 534f1809...). It is Piglet's final draft (525084dd...) with only the title and header changed ("Frozen as written", approved 20:34 ET). Code's frozen copy (238b504a...) is the same draft plus the six amendments from Code's review, which Code applied on reading Joe's "i approve" (20:3x ET) as approval of the draft with those fixes. Both were made on 11 Dec, before any shape was measured. The two readings of one approval produced two files. No copy was altered in transit.
- Rules: no rule in Piglet's version is contradicted by the amended version. Amendments 1, 5 (hold-out note) and 6 change wording only. Amendments 2-4 specify what Piglet's version left open, and the run used them: normalize, then train sentencepiece, then split pieces; Mandarin and Japanese given to sentencepiece raw; concept sets fixed from the whole core through the bootstrap. Amendment 5 (Icelandic statistic) concerns the subtitle arm, not yet run.
- Whether the results would differ under other readings of the open points is not known without rerunning. Under Piglet's wording, the run's choices are permitted readings, not departures. Decision on which file is the reference: Joe's.

## 2026-12-13 06:57 EST Reference protocol chosen
- Joe delegated the choice to Code. Reference: the amended copy, SHA-256 238b504afb6000758a656d0ba0ad93ad1aa06c72a4900649e3335f72c300acc0 (the one the run followed, with the fixes Joe read before approving). Piglet's "as written" copy (534f1809...) is archived beside it; nothing in it is contradicted.
- Also logged at Piglet's request: Japanese, Korean, Mandarin and Turkish being uncomputable as disagreement cases was an omission in the protocol (they are singleton families), not in the run.

## 2026-12-13 07:04 EST Piglet agrees with reference (a); fingerprint question closed
- Wording for the paper, from Piglet: the concept set is fixed from the whole core through every bootstrap draw, so the errors leave out the variation in which concepts a different sample would select. They may be slightly too small. No verdict is near enough to the line for this to matter.
- Code's note: the catalogue's half-sample errors are built the same way (concept set from the full field, field_level1.py). The same sentence applies to the catalogue ReadMes; not yet added.

## 2026-12-13 07:06 EST ReadMes: wart on fixed concept sets in the half-samples (Joe's approval); no number changed; fingerprints regenerated

## 2026-12-14 02:29 EST Cross-language: bootstrap stages complete (2,098 steps, no failures); hold-out replication and natural-cut labels
- Replication (tier-1 hold-out, 437 talks): H-family passes (BPE p 0.0004, unigram p 0.0042); H-culture fails (p 0.26, 0.34). Persian, Arabic and Hebrew again on the family side under both methods. The primary verdict replicates.
- Natural word cut ("robust to tokenization" label): tier 1 main: H-family fails (p 0.73), H-culture fails (p 0.39). Same in the hold-out. So the tier-1 verdict is NOT robust to tokenization. Tier 2: H-family passes (p 0.033; 0.029 with Persian ZWNJ split), H-culture fails, so the tier-2 family verdict earns the label, weakly. Hindi: culture under the subword cuts, family under the natural cut, so the label is withheld (disagreement flagged).
- WART, noticed at analysis: under the natural cut several percentile intervals for D do not contain their own point estimate (e.g. Persian, tier 1: D +0.001, 95% +0.016 to +0.037). The percentile bootstrap is badly biased for this statistic. Under the subword cuts the points sat at the edge of the intervals. The BCa intervals Piglet asked for are now more than cosmetic. Case calls that rest on these intervals, natural-cut ones especially, should be read with this in mind.
- Files: analysis/replication_2026-12-14.json, analysis/natural_2026-12-14.json (fingerprints in analysis/REPL_NATURAL_2026-12-14.sha256).

## 2026-12-14 02:48 EST Cross-language: frozen secondary analyses; then BCa intervals and the exploratory Confucian question (both added at analysis time)
- LOLO (frozen): family assigns 7-10 of 12 assignable languages correctly; culture 3-5 of 15. Arabic and Hebrew are right in every run; Portuguese, Polish and Persian are the usual misses.
- Check measure (dims 2-11): neither hypothesis passes in any run; family p 0.07-0.12. Frequency rule: r(primary - check, type/token) +0.13 to +0.35, p 0.08-0.31, so not frequency-driven; the disagreement stays unexplained.
- Agglutinative check (descriptive): Korean, Turkish and Persian lie within 0.00-0.13 of one another; Japanese lies 0.28-0.45 from all three.
- BCa (grouped jackknife, 40 talk groups, 107 jobs, no failures): under the subword cuts BCa agrees with the percentile intervals; every case still excludes zero and no call changes. Under the natural cut BCa is undefined or degenerate for several cases (every bootstrap value on one side of the estimate). Natural-cut case calls are unreliable and are reported as such.
- EXPLORATORY (no verdict): Confucian E under the subword cuts +0.10 to +0.12 (intervals well above zero), driven by Korean-Mandarin (0.13-0.14) and Japanese-Mandarin (0.17-0.20); Japanese-Korean is 0.31-0.34. Under the natural cut E is near zero or negative.

## 2026-12-14 04:55 EST Piglet's follow-ups (14 Dec), declared secondary, added after the results
- Step 1: the primary measure uses only the 10 largest POSITIVE eigenvalues, (sum p)^2 / sum p^2; negative (imaginary) eigenvalues are dropped from it by design ("effective real dimensions"). D = |x - mean(family-mates)| - |x - mean(zone-mates)| on that measure. Eigenvalue spectra were NOT saved, only derived measures. Per Piglet's rule, steps 3-4 wait for Joe's decision on the formula.
- Step 2: one build takes 0.9 s (tier 1, subword), 0.5 s (tier 1, natural) and 0.2-0.3 s (tier 2), single process. The bootstrap's ~3 s per draw came from 8 workers each running multithreaded maths (oversubscription). Future runs set one thread per worker.
- Step 5: LOLO against chance (10,000 label permutations, group sizes kept): family beats chance in every run (p 0.0003-0.024; chance mean about 2 right); culture never does (p 0.05-0.28).
- Step 6: wording of the 14 Dec report revised (BCa sentence, Persian not agglutinative, script point, natural cut not the same operation across languages, segmenters named).

## 2026-12-14 07:10 EST Working paper written (Joe: further incremental analysis not worth it; steps 3-4 not run)
- ~/Downloads/WORKING_PAPER_crosslanguage_and_instrument_2026-12-14.md

## 2026-12-14 07:33 EST Working paper revised per Piglet's five points
- (1) 2025 Blue essays rerun (~/asa/crossling/blue2025/): with the old tokenizer, Hindi and Mandarin lie 6-82 sd of the European five away; with tokenizer v2 they lie within error. Artefact claim confirmed and stated with the numbers. Hebrew stands out under both tokenizers (fewest tokens: granularity). First run's sentence splitting cut at wrapped lines; fixed before reporting.
- (2) '10 to 25 times' corrected to 9-13x (0.074 and 0.107 against 0.008), comparison named. (3) Precision paragraph names the measure and the frozen rule. (4) In-text citations added; Glottolog, TED2020/OPUS, sentencepiece/BPE/unigram, jieba, MeCab/fugashi, OpenSubtitles references added; wart: no Glottolog release archived. (5) 2.4 says 'equal in total eigenvalue'.
- Not yet posted: posting to comscij awaits Joe's confirmation.

## 2026-12-14 08:14 EST comscij: Working Papers section created and WP 2026-01 posted (Joe's instruction)
- https://comscij.com/working-papers ; paper at /working-papers/csj-wp-2026-01/ (rendered) with plain-text source. Commits e436cb8 and 3e4a9e1 on main (homepage link; the site renders no menu, so nav entries in _config.yml are not visible). Catalogue draft untouched on its branch.

## 2026-12-14 11:17 EST Specialization measures on all 22 fields (descriptive, after unsealing; Joe delegated the choice to Code)
- after_unsealing/specialization22.py and .json (fingerprints in SPECIALIZATION22.sha256). The script reproduces the 13-field discovery figures exactly (core 105; 36-46% of words; content 4.7-8.2%; Wikipedia 4.8%; unique mass 2.1-20.8%).
- All 22: core 84 concepts (42 operators, 42 content); core 34-45% of all words, content part 3.7-6.4% (Wikipedia 4.0%); unique mass share 0.6-14.6% (median 3.2%); Jaccard median 0.29 (0.18-0.62).
- Wart: several "unique" concepts are markup left in abstracts (mathbb, mathcal, ensuremath, fi, else, fig, jel, a Cyrillic letter). They are concepts in the entries too.
