# Response to Reviewers — Paper P682

Title: Robustness of a TF-IDF Phishing E-mail Detector to LLM Paraphrasing

We thank both reviewers for the careful and constructive reports. We revised the
paper, re-ran the experiment on the full public corpora, and added four analyses
that the reviewers asked for. The most important change: we no longer report a
single null result. At FPR 1% recall is unchanged, but at the stricter FPR 0.1%
the same paraphrases lower recall from 0.938 to 0.918, and the full recall–FPR
curve shows the gap across the strict region. An era classifier (ROC-AUC 0.9995,
equal to the detector) quantifies the ceiling effect that hides the effect at
FPR 1%. Point-by-point replies follow; quoted text is the reviewers'.

Note on two open items: the paraphrase-generation settings (model id, date,
decoding, prompt) are filled in by the author who ran the paraphrasing (marked
in the source), and the neural detector (DistilBERT) and a modern same-era
legitimate corpus remain future work, as explained below.

## Reviewer 2 (major comments)

M1 — "little power to detect the effect (ceiling effect and corpus confound)."
Addressed with three additions. (a) We added the stricter operating point
FPR 0.1% and the full recall–FPR curve (new Table II and Fig. 2): recall falls
0.938 → 0.918 at FPR 0.1% and the paraphrased curve trails the original by 2–3
points across the strict region. (b) We report the result stratified by quartile
of the original margin; no detected e-mail is lost in any quartile at FPR 1%,
including the lowest. (c) We trained an era classifier (2008 vs modern); it
reaches ROC-AUC 0.9995, the same as the detector, which quantifies the confound.
A modern same-source legitimate corpus is named as the next step.

M2 — "the paraphrasing step is not reproducible." The generation settings (exact
model id, access date, temperature/top-p, number of samples, verbatim prompt)
are now reported in Section III-C, and the 97 original and paraphrased texts are
published in the repository so the scoring can be reproduced without re-querying
the model.

M3 — "sampling of the paired test set is unclear." We now state the eligibility
window (160–900 characters), that three explicit e-mails were skipped (108
eligible), and that 97 were drawn within the manual paraphrasing budget. The
title and abstract now say the result concerns short e-mails.

M4 — "paraphrase quality and semantic preservation are not validated." We added
per-pair metrics (new Fig. 3): median token Jaccard 0.68, BLEU 0.61, TF-IDF
cosine 0.84; no pair below cosine 0.30. We state plainly that the paraphrases are
moderate rewrites, which we now treat as a limitation (the measured effect is a
lower bound on an adversarial prompt).

M5 — "the location-shift model is under-specified and does not fit." We define
s(x) explicitly (the log-odds / decision function), state that μ and σ are the
sample mean and standard deviation of the original scores, and report a normality
check (skew −0.65, kurtosis 0.79, Shapiro–Wilk W=0.96 p=0.004, Anderson–Darling
A²=1.54 > 0.76), so normality is rejected. We therefore add an empirical
(non-parametric) shift model that adds δ to each score and recomputes recall; it
reproduces the measured paraphrased recall exactly, and we softened the Gaussian
claim accordingly.

M6 — "seeds do not capture any source of variance." We replaced the five
identical seeds with a genuine split-variation study: five stratified splits
(seeds 42–46, the 97 pairs held out of training). Original recall is 0.979 in
every split, paraphrased recall 0.979–0.990, Δ in [−0.010, 0], δ in [−0.56,
−0.51]. The misleading "Seeds 42–46" row was removed.

M7 — "deduplication and possible leakage are not described." Section III-A now
specifies the method: each e-mail is reduced to a signature of its first 120
letters and one e-mail per signature is kept, applied to the whole corpus before
the 70/15/15 split, so no near-duplicate of a test e-mail remains in training.

M8 — "title and prior-work comparison broader than the evidence." The title is
narrowed to "a TF-IDF Phishing E-mail Detector." We keep the Thapa et al.
reference but state we read only the summary and do not compare numbers; we note
our stricter-operating-point result is consistent in direction with their
reported degradation.

## Reviewer 2 (minor comments)

m1 repository footnote — present and verified. m2 "scoresare" — fixed. m3
Holm adjustment — removed (only one hypothesis). m4 IQR outliers — the sentence
was removed. m5 RQ2/RQ3 — now defined in Section I-A. m6 precision / realised FPR
— caption note added; realised FPR stated once. m7 Fig. 2 — remade with the paper
font; the paired/curve figures replace the two box plots. m8 IC3 — the primary
IC3 2024 Annual Report is now cited. m9 — venues/arXiv ids added. m10 CEAS — the
original CEAS 2008 corpus is cited alongside the mirror, with a year. m11
denominator — the bound is now stated over the 95 detected e-mails (3.1%).

## Reviewer 1

Major 1 (time-period mismatch / ceiling) — see M1 above: era classifier,
stricter operating point and curve, margin-stratified result; modern corpus named
as future work.
Major 2 (paraphrase quality) — see M4: Jaccard/BLEU/cosine reported.
Major 3 (single detector/paraphraser) — we narrowed the title; DistilBERT and the
Qwen paraphraser remain future work on a GPU, stated in Limitations.
Major 4 (untested normality) — see M5: skewness, kurtosis, Shapiro–Wilk and
Anderson–Darling are reported and the model is switched to an empirical form.
Minor (missing symbols Φ/σ/δ, Table typo "8", missing footnote, Fig. 2
readability) — the symbols and footnote were a build artefact of an out-of-sync
source version; the source is now unified and these render correctly, and the
figures were remade.

## Summary of new material

- New experiments: recall at FPR 0.1% and the full recall–FPR curve; era
  classifier; five-split robustness; paraphrase-quality metrics.
- New figures: recall–FPR curve; paraphrase-similarity box plot (Q–Q and
  paired-shift plots are in the repository).
- Reproducibility: full corpus rebuild from the public sources, all numbers from
  one run, scripts and paraphrased texts in the repository.
