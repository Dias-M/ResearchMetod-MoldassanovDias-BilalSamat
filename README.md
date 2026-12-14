# Robustness of a TF-IDF Phishing E-mail Detector to LLM Paraphrasing

## Authors

Dias Moldassanov, Bilal Samat. Narxoz University, Research Methods course.
Supervisor: Aisultan Shoiynbek.

## Overview

LLMs can rewrite phishing e-mails in fresh wording. This project measures whether such paraphrasing lowers the
recall of a text-based phishing detector (TF-IDF + logistic regression) at a fixed false-positive rate. The same 97
test e-mails are scored in original and paraphrased form, with the threshold fixed on original validation data.

| | FPR 1% | FPR 0.1% (exploratory) |
|---|---|---|
| Recall, original | 0.979 (95 of 97) | 0.938 (91) |
| Recall, paraphrased | 0.979 (95 of 97) | 0.918 (89) |
| Lost / gained | 0 / 0 | 3 / 1 |
| Exact McNemar p, one-sided | 1.0 | 0.31 |

At FPR 1% no e-mail is lost (95% upper bound of the lost share: 3.1%). The difference at FPR 0.1% is not significant.
Legitimate mail is from 2008 and phishing is modern, so the task is easy and the result is limited to this corpus pair.

| What | Where |
|---|---|
| Paper (LaTeX source, PDF) | `paper/` |
| Response to reviewers, revision table | `RESPONSE_LETTER.md`, `REVISION_TABLE.md` |
| Defense slides (open in a browser) | `slides/defense.html` |
| Notes on the reported run | [`docs/run_notes.md`](docs/run_notes.md) |

The original plan ([`docs/experiment_plan.md`](docs/experiment_plan.md)) also covered DistilBERT, a zero-shot LLM and
training on paraphrases. These parts were not run.

## Repository structure

```
.
├── config/config.yaml        experiment parameters, seeds, paths, timeouts
├── data/
│   ├── README.md             data sources and schema
│   └── sample/emails.csv     10 synthetic rows for the smoke run
├── docs/
│   ├── methodology_card.md   Methodology Passport Card
│   └── experiment_plan.md    detailed experiment plan
├── notebooks/                smoke test and data analysis
├── paper/                    paper source and PDF
├── reports/                  figures and Task 3 report
├── results/                  metrics and predictions of the reported run
├── scripts/                  pipeline steps 00..05, revision analyses 06..08
├── slides/                   defense slides
├── src/
│   ├── benchmark.py          benchmark runner (writes results/benchmark.log)
│   └── phishrobust/          data, models, metrics, paraphrase, stats
├── tests/                    unit tests
├── Dockerfile  docker-compose.yml  requirements.txt  Makefile
└── LICENSE
```

## Planned benchmarks

Only B0 and B1 were run.

| ID | Detector | Trained on | Evaluated on | Purpose |
|----|----------|------------|--------------|---------|
| B0 | TF-IDF + LR | original | original phishing | baseline |
| B1 | TF-IDF + LR | original | paraphrased phishing | RQ1, RQ2 |
| B2 | DistilBERT | original | original phishing | baseline |
| B3 | DistilBERT | original | paraphrased phishing | RQ1, RQ2 |
| B4 | Zero-shot LLM | none | original phishing | baseline |
| B5 | Zero-shot LLM | none | paraphrased phishing | RQ1, RQ2 |
| B6 | TF-IDF + LR | original + paraphrased | paraphrased phishing | RQ3 |
| B7 | DistilBERT | original + paraphrased | paraphrased phishing | RQ3 |

Primary metric for every row: recall at FPR = 1% (threshold fixed on validation ham).

## System requirements

- Docker 24 or newer (or Python 3.11.9 with `pip install -r requirements.txt`)
- 8 GB RAM and 10 GB free disk for the full experiment (the sample run needs far less)
- GPU optional; DistilBERT and the LLM are slow on CPU
- Internet access for the full experiment (datasets and model weights)

## Quickstart

Runs the whole pipeline on the sample data and writes `results/benchmark.log`:

```bash
git clone https://github.com/Dias-M/ResearchMetod-MoldassanovDias-BilalSamat.git && cd ResearchMetod-MoldassanovDias-BilalSamat
docker build -t phish-robust .
docker run --rm -v "$(pwd)/results:/workspace/results" phish-robust
```

A successful run ends with `BENCHMARK OK`. Numbers from the sample (2 test e-mails) are meaningless; the run only
proves that the pipeline works. For the real experiment, get the data first (see `data/README.md`), then run
`python src/benchmark.py --full`. JupyterLab: `docker compose up`, then open http://localhost:8888.

## Reproducibility

Direct dependencies are pinned to exact versions in `requirements.txt` and the base image is pinned
(`python:3.11.9-slim`). Seeds and all parameters live in `config/config.yaml`. Every benchmark run logs the Python,
OS and library versions.

Numbers of the revised paper (Phishing Pot at commit 80a4867 and `CEAS_08.csv`, see `docs/run_notes.md`):

```bash
python scripts/00_build_corpus.py --phish-dir <phishing_pot>/email --ceas <CEAS_08.csv>
python scripts/02_prepare_data.py
python scripts/07_final_analysis.py          # operating points, curve, splits, similarity
python scripts/08_near_duplicate_check.py    # near-duplicates removed from training
```

## Citation

```bibtex
@misc{moldassanov_samat_2026_phishing_paraphrase,
  author = {Moldassanov, Dias and Samat, Bilal},
  title  = {Robustness of a TF-IDF Phishing E-mail Detector to LLM Paraphrasing},
  year   = {2026},
  url    = {https://github.com/Dias-M/ResearchMetod-MoldassanovDias-BilalSamat}
}
```

## License

MIT, see [`LICENSE`](LICENSE). Datasets keep their own licences.

## Task 3: results, analysis and visualization

| What | Where |
|---|---|
| Step-by-step commands from corpora to report | [`docs/task3_runbook.md`](docs/task3_runbook.md) |
| Domain model: STRIDE matrix, attack tree, metric points, mathematical model | [`docs/domain_model.md`](docs/domain_model.md) |
| Processing (outliers flagged not removed, bootstrap CI over seeds, guardrail FPR <= 2%) | `src/process_data.py` |
| Mathematical model (location shift of detector scores) | `src/signal_model.py` |
| Figures (fig1-fig3, `.pdf` + 300 DPI `.png`) | `src/visualize.py`, `reports/figures/` |
| Analysis notebook | `notebooks/01_data_analysis.ipynb` |
| Corpus build (English filter, dedupe, leakage markers) | `scripts/00_build_corpus.py` |
| Report built from the real result files | `src/make_report.py` -> `reports/TASK3_report.pdf` |

**Reported run (see [`docs/run_notes.md`](docs/run_notes.md)).** Real data: Phishing Pot (1,639 phishing e-mails after cleaning) and CEAS-08 ham (14,865). 97 matched test pairs; detector TF-IDF + LR. Result: recall at FPR = 1% is 0.979 on original and on paraphrased e-mails (none of the 95 detected e-mails lost, upper 95% bound on the lost share 3.1%), although paraphrasing lowers the score by 0.53 on average (95% CI [-0.67, -0.39]); the detector has a large safety margin on this data. Deviations from the plan (paraphrases written by Claude instead of Qwen2.5-1.5B, DistilBERT / zero-shot LLM / RQ3 not run) are listed in the notes.

The report and the notebook accept only a real run (>= 2 seeds, >= 30 matched phishing pairs); the 10-row sample is for code checks only.
