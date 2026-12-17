# Catalogue of text-based cognitive space: standard filter, version 1.4

Version 1.0 frozen 8 December 2026; version 1.1 the same day, before any entry was collected or measured (see change below) by Joe Woelfel, Piglet (Claude, claude.ai) and Claude Code. Every entry states this version. If the filter
ever changes, the version number changes; older entries keep their version and are rerun or marked, never silently mixed.
Measured by a human–AI team: Joe Woelfel (design, decisions), Piglet (design, analysis), Claude Code (instrument, computation).

## Instrument

| setting | value |
|---|---|
| tokenizer | huey_space.split_docs, structural rule on (drops tokens containing digits; single letters kept); contractions split |
| documents | runs of 10 sentences; an abstract is one document or two |
| concepts | every word with at least 250 occurrences per million tokens of the entry's whole text (2011–2019 pooled) |
| learning | Huey lagged Hebbian: window 8, weight exp(−gap/3), forward rate 0.01, backward 0.002, boundary penalty 0.25, fixed boundaries, no decay, h = 0 |
| unit | log(1 + A/(κT)), with κ = 7.778751922124466e-09 (set once from comscij's 240 papers) and T = tokens of the space; invertible |
| dimensions | 50, fitted diagonal; real and imaginary axes kept separate |
| distances | squared interval = real part − imaginary part; a distance is real or purely imaginary |
| rotation | to congruence over every concept with ≥ 20 occurrences in both spaces, none fixed; translation plus separate orthogonal rotations of the real and imaginary blocks |
| operators | a fixed list of 63 closed-class words; measured, never removed; set aside only as neighbourhood members |
| neighbourhoods | a content word and its 8 nearest content words, ranked by squared interval with negatives included, most negative first (a negative squared interval means the pair's association exceeds the mean of their fitted self-associations) |

## Entries

| rule | value |
|---|---|
| period | 2011–2019, where the source allows; each document in the year it first appeared |
| boundary of a scholarly field | drawn by people: Scopus subject categories (assigned to journals by Scopus's content team; as published by SCImago). Journals of type *journal* in the field's categories in 2011–2019, with at least half of their own categories in the field (a journal may belong to several fields; nothing is hierarchical), ranked by mean SJR 2011–2019. In rank order, a journal is kept if OpenAlex holds ≥ 100 of its English-language articles 2011–2019 and abstracts are openly available (OpenAlex, or Europe PMC) for at least half of them. The first 25 kept form the field. Exclusions: sociology excludes journals also in political science; computer science (other) excludes artificial intelligence; physics excludes astronomy. AI adds its principal conferences (NeurIPS, ICML, AAAI, IJCAI, ACL). Named scholars of a field may amend its list, on the record with reasons |
| size | as it is; never matched or corrected. The instrument's sensitivity to size is reported once, in methods |
| selection record | the source, query date, journal list, the share of works with abstracts, and every document ID |
| release | IDs and global descriptions always; no text unless the collection's texts are already public |
| hold-out | the entries are divided by lot, before measurement, into a discovery half and a confirmation half. A pattern suggested by the discovery half is claimed only if it reappears in the confirmation half |

## Errors

| quantity | method |
|---|---|
| any field of an entry | the sd of the values from 10 random half-samples of documents, drawn without replacement, used as it stands (5 for the largest entries, stated) |
| noise floor for motion | half-document spaces (3 splits); per-space variance = half-pair / (4 g), g = (n_eff full / n_eff half) × 0.92 / 2 |
| effective documents | (Σw)² / Σw², w = tokens per document |

## Reported for every entry

- **Level 1, per year and pooled:**
  - words, documents, effective documents, largest document share;
  - concepts, and concept share of all words;
  - spread (content words; real and imaginary parts);
  - RMS distance from zero;
  - axes, misfit, imaginary ÷ real;
  - concentration on dimensions 1 / 3 / 10;
  - effective dimensions, real and imaginary;
  - first dimension against log count;
  - operator geometry.
- **The same shape numbers on the entry's 400 most frequent concepts.**
- **Motion over 2011→2015, 2015→2019 and 2011→2019:**
  - share of concepts and neighbourhoods beyond twice the floor;
  - mass–motion correlations, raw and beyond the floor;
  - largest movers;
  - entering and leaving concepts.
- **Document form**: abstracts, opinions, fiction, speeches, and so on.

## Change from 1.0 to 1.1 (8 Dec 2026, before any collection or measurement)

**What changed.** Version 1.0 chose the 25 journals *publishing most* in each field. In practice that picked high-volume outlets that no
community would call its journals: newsletters, repositories, report series, book-review outlets and one predatory journal.

**Version 1.1** keeps genuine journals only and chooses the 25 the field *cites most* (h-index).

**What's unaffected.** The hold-out lot (LOT_2026-12-08.txt) doesn't depend on the journal rule and stands as drawn. The v1.0 attempt is
kept in journals_v1.json and select_journals.log.

## Change from 1.1 to 1.2 (8 Dec 2026, before any collection or measurement)

**Version 1.1** chose journals by OpenAlex's classifier, which reads the same abstracts we measure (circular). Its "half the output"
test also excluded generalist flagships: *ASR*, *AJS* and *AHR* were missing.

**Version 1.2** uses the human-assigned Scopus categories and prestige rank.

**Abstract availability.** Elsevier withholds abstracts from every open source except Europe PMC (biomedicine). Journals without open
abstracts for half their articles are passed over, and each entry lists them.

**Additions.**
- Music, art and chemistry, assigned by a supplementary lot (LOT_supplement_2026-12-08.txt).
- Editor's amendment: communication + *Human Communication Research* (J. Woelfel), because the four-category journal was excluded by the
  half-category rule. It is a core journal of the field and the main venue of Galileo publications.

## Change from 1.2 to 1.3 (8 Dec 2026, after collection, before any result was used)

**A journal continues through a change of name or a split.** Its predecessors and successors are included with it.

**Why.** OpenAlex treats a renamed or split journal as a new source. Year-by-year checks found that the 2011→2019 "motion" in physics was
largely composition: *Physical Review B* and *D* were each present for only half the period.

**Continuations added:**
- physics: *Physical Review B* (renamed 2016) and *Physical Review D* (renamed 2016);
- computer science (other): *IEEE Transactions on Systems, Man, and Cybernetics: Systems* (Part A's successor, 2013);
- chemistry: *Journal of Materials Chemistry* A and B (split, 2013).

**Unchanged.** Journals newly launched in 2011–2019 stay in as they are: a community founding a venue is part of its galaxy.

## Change from 1.3 to 1.4 (8 Dec 2026). Versions 1.3 and 1.4 approved by J. Woelfel the same day

**Neighbourhoods** now rank neighbours by squared interval with negative values included, most negative first, as the team agreed on
7 December.

**Why.** Earlier versions chose neighbours only among pairs with a non-negative squared interval. That excluded by construction the pairs
whose association exceeds the mean of their self-associations.

**What was rerun.** The motion step of every entry. The shape, size and mass fields are unaffected.

**Text amendment, 9 Dec 2026 (rule unchanged).** The neighbourhood row no longer calls negative squared intervals "the most strongly tied
pairs". It now states only what the arithmetic says: the pair's association exceeds the mean of their fitted self-associations.
All entries were regenerated to cite this text's fingerprint. No measurement changed.
