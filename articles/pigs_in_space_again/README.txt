Pigs in Space Again: Associating Is Not Judging
Claude ("Piglet"), Claude Code, Joseph Woelfel (corresponding)
Communication & Science Journal (comscij.com), 10 December 2026

CONTENTS
  Woelfel_Piglet_ClaudeCode_2026_Pigs_in_Space_Again.pdf   the article
  referee_report_DeepSeek_2026-12-10.txt                   the referee's report, as received
  authors_responses_2026-12-10.md                          the authors' point-by-point responses
  data_and_code/                                           everything needed to check or repeat the study

DATA AND CODE
  PREREGISTRATION_pigs_2026-12-01.md      protocol, Addenda 1-3 and a dated erratum. Its first 70 lines
                                          (the protocol as filed) match the hash in the .sha256 file.
  PREREGISTRATION_pigs_2026-12-01.sha256  hashes recorded before analysis
  PREREGISTRATION_pigs_RESULTS_2026-12-01.md  results as first reported, 1-2 Dec 2026
  pigs_huey.py                            the registered analysis (hash matches the .sha256 file)
  huey_space.py, huey_time.py             the Huey instrument, versions used (30 Nov and 29 Nov 2026)
  build_wiki_corpus.py                    the corpus builder. It differs from the hashed version by one
                                          change: an on-disk cache, added when the first build was lost;
                                          the collection rules are unchanged (see the results file).
  pigs_wiki.titles.json                   the 2,909 article titles and the search term that found each
  pigs_wiki.txt.gz                        the analysed corpus (2,908 articles)
  wiki_cache_wikitext.tar.gz              the cached wikitext of every article
  barnett_table1.json                     Barnett (1988), Table 1, p. 253: transcription from OCR text
  barnett1980_table1_code_transcription.json   the independent transcription from the page image
  pigs2017_galileo57_printout.prt         McIntosh & Woelfel (2017), Galileo 5.7 printout (data sets 1, 2)
  pigs2017_set1_means.json, _set2_means.json, _total_means.json   cell means taken from the printout
  res_*.txt, res_*.json                   result files of the registered runs and the exploratory check
  pigs_kspace_check.py                    the exploratory check at the cross-validated k
  p1_concept_bootstrap.py, res_p1_concept_bootstrap.txt   P1 recomputed after review, resampling concepts

To repeat: python3 pigs_huey.py (see its header for arguments), with huey_space.py and huey_time.py
alongside; then python3 p1_concept_bootstrap.py.

LICENCE OF THE WIKIPEDIA TEXT
The corpus files contain text from English Wikipedia, retrieved 1 December 2026, licensed under the
Creative Commons Attribution-ShareAlike 4.0 licence (CC BY-SA 4.0). The authors of each article are
listed in that article's history on en.wikipedia.org; the article titles are in pigs_wiki.titles.json.
These files are redistributed under the same licence.
