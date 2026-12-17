# Catalogue of text-based cognitive space: standard filter, version 1.1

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
| neighbourhoods | a content word and its 8 nearest content words (squared interval ≥ 0) |

## Entries

| rule | value |
|---|---|
| period | 2011–2019, where the source allows; each document in the year it first appeared |
| boundary of a scholarly field | its journals: among OpenAlex sources of type *journal* with at least half their 2011–2019 English articles in the field and at least 100 English articles with abstracts, the 25 with the highest h-index (the journals the field cites most); candidates are the 200 sources publishing most in the field. OpenAlex primary subfields are used only to choose journals. Everything those journals published (English, articles, with abstracts) |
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
