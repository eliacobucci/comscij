---
layout: page
title: "Protocols and change log"
permalink: /catalogue/protocols/
---

Every rule the catalogue was measured under, with its SHA-256 fingerprint, so that anyone can check that nothing was changed after the
fact. The fingerprints of all files on this page are in [FILES.sha256](FILES.sha256).

## The standard filter

The procedure every entry was measured under. Each version was frozen before use; v1.2–v1.4 were approved by J. Woelfel on
8 December 2026. **Every entry was measured under v1.4.**

| version | file | SHA-256 |
|---|---|---|
| v1.0 | [FILTER_v1.0.md](FILTER_v1.0.md) | b4e0f2f5… |
| v1.1 | [FILTER_v1.1.md](FILTER_v1.1.md) | 173f8c54… |
| v1.2 | [FILTER_v1.2.md](FILTER_v1.2.md) | 0db52d2d… |
| v1.3 | [FILTER_v1.3.md](FILTER_v1.3.md) | 89bf1c9f… |
| **v1.4** | [FILTER_v1.4.md](FILTER_v1.4.md) | **acfb81e2…** (the fingerprint quoted in every entry's ReadMe) |

The fingerprints of the frozen filter files and code at freezing: [FROZEN_2026-12-08.sha256](FROZEN_2026-12-08.sha256).

## The seal and the confirmation

1. **8–9 December 2026.** The 22 fields were divided by lot into a discovery half (13) and a confirmation half (9). After measurement,
   the confirmation half's 108 files were fingerprinted: [SEALED_2026-12-09.sha256](SEALED_2026-12-09.sha256), manifest fingerprint
   8d681412… ([SEALED_manifest_fingerprint.txt](SEALED_manifest_fingerprint.txt)).
   - **The seal was imperfect.** It was applied after measurement, and before it was applied, one member of the team saw the summary of
     one sealed entry, communication. Every confirmatory test was therefore also run without communication, and a prediction counted only
     if it held there too.
2. **11 December 2026, 06:08 ET.** Four predictions, derived from the discovery half only, were approved and frozen:
   [PREDICTIONS_sealed_nine_2026-12-11.md](PREDICTIONS_sealed_nine_2026-12-11.md), SHA-256 c34f95d8….
3. **11 December, 06:11.** All 108 sealed files were rechecked against their fingerprints (108 matched), and the seal was opened.
4. **The tests were run once:** [CONFIRMATION_RESULTS_2026-12-11.txt](CONFIRMATION_RESULTS_2026-12-11.txt)
   ([json](CONFIRMATION_RESULTS_2026-12-11.json)).
   - P1 confirmed; P2 confirmed; P3b confirmed.
   - P3a not confirmed; P4 not confirmed.

**After unsealing:**
- Specialization measures across all 22 fields, descriptive and not predicted: [specialization22.json](specialization22.json).
- ReadMe fingerprints after the warts were added (no number changed): [READMES_v1.1_2026-12-11.sha256](READMES_v1.1_2026-12-11.sha256).

## Change log

[CHANGE_LOG_code.md](CHANGE_LOG_code.md) is Code's dated log, from 11 December 2026 on. It records every step, check, correction and
wart since the predictions were frozen. It includes work on the cross-language study (C&SJ WP 2026-01), which shares the instrument.

**Not yet posted:** the project's earlier log, from the filter decisions of 8 December to the seal, is kept by Piglet. It will be added
here before Release 1.
