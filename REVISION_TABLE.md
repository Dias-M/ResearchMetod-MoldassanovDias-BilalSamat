# Revision table — Paper P682

| Comment | Issue | Change | File |
|---|---|---|---|
| R2 M1 / R1 Major1 | Ceiling effect, null predetermined | Added FPR 0.1% point + full recall–FPR curve (0.938→0.918), margin quartiles, era classifier (AUC 0.9995) | 03_results.tex, 02_methodology.tex, fig6 |
| R2 M2 | Paraphrase step not reproducible | Report model id, date, decoding, prompt; publish 97 texts | 02_methodology.tex (FILL), data/processed/paraphrases.csv |
| R2 M3 | Sampling of 97 unclear | State window 160–900, 108 eligible, budget-limited n=97; "short e-mails" in title/abstract | 02_methodology.tex, main.tex |
| R2 M4 / R1 Major2 | Paraphrase quality not validated | Jaccard 0.68, BLEU 0.61, cosine 0.84; limitation added | 03_results.tex, fig7, 04_discussion.tex |
| R2 M5 / R1 Major4 | Model under-specified, normality untested | Define s(x), μ, σ; Shapiro/Anderson/skew/kurtosis; empirical shift model (exact) | 02_methodology.tex, 03_results.tex |
| R2 M6 | Seeds capture no variance | Five-split robustness (recall 0.979, Δ in [−0.010,0]); removed seeds row | 02_methodology.tex, 03_results.tex |
| R2 M7 | Dedup/leakage not described | Signature = first 120 letters, one per signature, before split | 02_methodology.tex |
| R2 M8 / R1 Major3 | Title/comparison too broad | Narrowed title; Thapa summary-only, no numeric compare | main.tex, 04_discussion.tex |
| R2 m1 / R1 | Missing repo footnote | Footnote with URL present | 02_methodology.tex |
| R2 m2 | "scoresare" typo | Fixed | 02_methodology.tex |
| R2 m3 | Holm adj. with one hypothesis | Removed | 03_results.tex |
| R2 m4 | IQR outliers not reported | Sentence removed | 02_methodology.tex |
| R2 m5 | RQ2/RQ3 undefined | Defined in Intro | 01_introduction.tex |
| R2 m6 | Precision / realised FPR | Caption note; FPR stated once | 03_results.tex |
| R2 m7 | Fig 2 font / box plots | Replaced with curve + similarity figures | fig6, fig7 |
| R2 m8 | IC3 via vendor blog | Primary IC3 2024 report cited | references.bib |
| R2 m9 | Missing venue/arXiv | Added | references.bib |
| R2 m10 | CEAS-08 entry weak | Original CEAS 2008 + year/URL | references.bib |
| R2 m11 / R1 | Denominator of bound | Bound over 95 detected = 3.1% | abstract, 03_results.tex |
| R1 minor | Symbols Φ/σ/δ, "8", footnote | Build-artefact of out-of-sync source; source unified, renders correctly | all paper/ files |

Open items for the authors: fill paraphrase-generation settings (M2); DistilBERT
and a modern same-era legitimate corpus remain future work (stated in Limitations).
