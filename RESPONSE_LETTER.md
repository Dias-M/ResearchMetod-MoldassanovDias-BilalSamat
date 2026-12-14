# Response to Reviewers, Paper P682

Title: Robustness of a TF-IDF Phishing E-mail Detector to LLM Paraphrasing

We thank both reviewers. We rebuilt the corpus from the public sources at the commit named in the paper, re-ran the experiment and added the analyses listed below. The main finding has not changed: at FPR 1% recall is 0.979 for originals and paraphrases and no e-mail is lost. At the stricter FPR 0.1% recall is 0.938 and 0.918 (three e-mails lost, one gained), which is not statistically significant (one-sided exact McNemar p = 0.31). We therefore do not claim a loss there, and we say that 97 pairs cannot exclude one.

Three requests are met only in part: the exact generation settings (M2), a check of meaning preservation (M4), and a legitimate corpus of the same era with further detectors (M1, M8). They are named as limitations in the paper.

## Reviewer 2, major comments

M1, low power and corpus confound. We added FPR 0.1% with the paired test and a bound (Table II), the recall curve over target FPR (Fig. 2), and the loss by quartile of the original margin (no loss in any quartile at FPR 1%). The confound remains. In our data era, source and class coincide, so an era classifier would have the same labels as the detector and could not separate the two. This is now stated in the Discussion, and the claims are limited to this corpus pair.

M2, reproducibility of paraphrasing. Partly resolved. Section II-C gives the recorded instruction, the number of paraphrases per e-mail and the period of generation (28 October to 3 November 2026). The exact model version, decoding settings and verbatim prompt were not recorded, and the paper says so. The 97 paraphrases are in the repository with identifiers. The originals are rebuilt from the public corpus by scripts 00 and 02, so the scoring can be repeated without the model.

M3, sampling. Of 246 test phishing e-mails, 111 have 160 to 900 characters; 100 were drawn at random with seed 0, and three explicit adult e-mails were skipped, which gives 97. The abstract now says that the e-mails are short.

M4, paraphrase quality. Partly resolved. We report token Jaccard (median 0.68), BLEU (0.61) and TF-IDF cosine (0.84). These measure shared wording, not meaning. No semantic model or independent reader checked the pairs, and this is listed as a limitation.

M5, shift model. s(x) is defined as the log-odds; mu and sigma are the sample mean and standard deviation of the original scores. Normality is rejected (skewness -0.65, excess kurtosis 0.79, Shapiro-Wilk W = 0.96, p = 0.004, Anderson-Darling 1.54 against 0.76). We added a form without a distributional assumption. It gives 95 detected e-mails against 95 measured at FPR 1%, and 88 against 89 at FPR 0.1%. Both forms use the shift measured on the same pairs, so we present them as a description, not a prediction. The break-even shift (-1.09) is computed from the modelled original recall, which is now stated next to Eq. (5).

M6, seeds. The row with five identical seeds is removed. We now split the corpus five times with the 97 pairs held out. Original recall is 0.979 in every split, paraphrased recall 0.979 to 0.990, and the shift lies between -0.56 and -0.51.

M7, deduplication and leakage. The method is described: one e-mail per signature of the first 120 letters, applied before the split. Checking it, we found that it misses copies with a different opening: 35 of the 97 test e-mails have a training e-mail with cosine of at least 0.8. We removed the 90 training e-mails concerned and retrained. At FPR 1% the result is the same (95 and 95, none lost). At FPR 0.1% recall is 0.887 and 0.856 (p = 0.23).

M8, title and prior work. The title names the TF-IDF detector. We read only the summary of Thapa et al. and make no numerical comparison.

## Reviewer 2, minor comments

- m1: the repository URL is in a footnote and can now break across lines; it ran past the column edge before.
- m2: typo corrected.
- m3: the Holm adjustment is removed, as there is one hypothesis.
- m4: the sentence on IQR outliers is removed.
- m5: RQ2 and RQ3 are defined in Section I-A and marked as future work.
- m6: the caption says that precision reflects the test class ratio.
- m7: the former Fig. 2 is replaced by the recall curve.
- m8: the FBI IC3 2025 annual report is cited directly; the vendor blog is removed.
- m9: venue and arXiv identifiers are added where we have them.
- m10: the CEAS 2008 challenge is cited next to the mirror we used.
- m11: the bound is computed over the 95 detected e-mails (3.1%).

## Reviewer 1

Major 1 (time mismatch, ceiling): see M1. Not resolved by new data; stated as the main limitation.
Major 2 (paraphrase quality): see M4.
Major 3 (one detector, one paraphraser): the title and claims are narrowed. DistilBERT, the zero-shot LLM and the Qwen paraphraser were not run.
Major 4 (normality): see M5.
Minor (symbols, table typo, footnote, figure): the symbols and the footnote are present in our copy of the PDF, so we could not reproduce their absence. The tables were rewritten and the figure replaced.
