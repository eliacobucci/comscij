# Pigs in Space Again: Associating Is Not Judging. Authors' responses to the referee

Referee: DeepSeek, chosen by the editor (an author of the paper) in place of editorial review. DeepSeek is also the model whose questionnaire answers the paper reports under Exploratory findings. Report received 10 December 2026; recommendation, major revision. Every point was checked against the draft of 2 December. Responses follow the report's numbering.

## 1. Errors of fact, arithmetic or statistics

**(a), (b) Resampling unit for P1. Accepted; this changes the result.** The draft did state the unit (2,000 resamples of 200 document blocks), but the referee's substantive point is right. That interval resamples only the text and holds the 45 pairs fixed. Pairs that share a concept are not independent, which is why the human–human intervals resampled concepts. Recomputed by resampling the ten concepts (`p1_concept_bootstrap.py`, 5,000 resamples, seed 20261210):

- Huey vs 1980: −0.15 [−0.62, +0.62]
- Huey vs 2017 control: +0.29 [−0.10, +0.65]
- Huey vs 2017, all respondents: +0.07 [−0.46, +0.72]

None can be told from zero, so P1 now fails against both standards. The draft reported it as holding against the 2017 control. Both intervals are now in the table, and the error is listed under Errors.

**(c) Table row "Barnett 1980 vs 1980 vs 2017 primed group". Not in the draft.** The row reads "Barnett 1980 vs 2017 primed group (people vs people)".

**(d) "0.45 with no interval" vs 0.69 in the text. Not in the draft.** The table gives 0.69 [0.34, 0.90], matching the text. We could not find 0.45 anywhere in the paper.

**(e) "The more precise the human measurement, the less Huey agrees". Accepted.** Withdrawn. With the corrected intervals no ordering among Huey's correlations can be claimed, and the text now says so.

**(f) "All 2,000 bootstrap resamples". Accepted.** Now reads "all 2,000 resamples of the text"; the construction of the blocks is described in the method table.

**(g) The k = 50 check. Accepted.** It was already under Exploratory findings. Its closing sentence is softened to "in this check… does not appear to be an artefact", and it now notes that the sign of the agreement with the 2017 control depends on the choice.

**(h) Synonym neighbourhoods in the abstract.** The abstract already introduces them as "an exploratory finding". No change.

**(i) "Equals" (0.68 vs 0.71). Accepted.** Now "is similar to", with both intervals: 0.71 [0.42, 0.91]; 0.68 [0.39, 0.90].

**(j) 2,908, 2,909 and 2,910 articles. Accepted.** Explained in the method table: the first build (lost) returned 2,910; the second returned 2,909; one had no text left after cleaning, so 2,908 were analysed.

## 2. Claims stronger than the evidence

**(a) "Associating is not judging". Partly accepted.** The Discussion now separates our reading (an association records what is talked about together; a Galileo distance records what is judged different) from what the data show directly: associating, measured this way, does not reproduce judging. The title is kept. It names the hypothesis the evidence supports, and the qualification is in the text.

**(b) "Which is why the agreement is not simply zero". Accepted.** Removed. In its place is the exploratory breakdown by pair type the referee asked for, labelled as exploratory and post hoc, without intervals: animal–animal +0.55 and +0.65, evaluative–animal +0.02 and +0.12, evaluative–evaluative −0.52 and −0.20 (against 1980 and the 2017 control).

**(c) "First comparison". Accepted.** Qualified: "apart from the unrecorded exercise described next".

**(d) The DeepSeek hypothesis in the Discussion. Accepted.** Reduced to a statement that the question is open and that the proposed pre-registered test is the way to answer it.

**(e)** See 1(e).

## 3. What a reader needs to repeat the study

Accepted throughout. The method table now gives:

- Huey's learning rule: the lag in concepts, η = 0.01, τ = 3, the backward rate at one fifth, the sentence-boundary factor of 0.25, no decay and no normalization;
- the search (Special:Search, articles only, relevance order, redirects skipped) and the corpus file's SHA-256, stating that the cached wikitext, not live Wikipedia, was analysed;
- exact respondents per cell (control 95–111, median 104; primed 101–113, median 108);
- how the blocks were formed and why a resample is a weighted sum of blocks;
- the ten concepts whose 45 pairs are the primary set;
- a summary of the three addenda.

All files are published with the paper, including Barnett's Table 1 in machine-readable form.

## 4. Pre-registered vs exploratory

Accepted. The abstract labels each correlation as pre-registered or exploratory and states that the 0.86 pools all respondents, while P1 uses the 2017 control. The observation that the order below *pig* does not match Thorndike–Lorge is now labelled as not pre-registered. The distances among the four synonyms are given.

## 5. Other

**(a) Conflict of interest. Accepted.** A statement under the author list names the editor-author, the substitute review, DeepSeek's double role, and how the review was handled.

**(b) Non-human data. Accepted.** The Results now say that a pre-analysis check used a file later found to hold a language model's answers, and that nothing reported depends on it.

**(c) Verification. Accepted.** The Responsibility statement now says who ran and who checked what.

**(d) Note 1. Accepted.** Moved from the Introduction to Related work, retitled "An unrecorded precedent", and stated to carry no evidential weight.

**(e) The evaluative subset.** See 2(b).

**(f) The abstract's human baseline.** See 4.

## A correction of our own

The draft gave Huey's correlation with the 2017 control as +0.30. The script gives 0.2945; the draft rounded its three-place printout (+0.295) a second time. The revision gives +0.29 throughout. The value is unchanged; only its rounding is corrected.

We thank the referee. Its most important point corrected a result we had reported wrongly.
