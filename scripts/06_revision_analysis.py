"""Revision analysis for P682 (reviewer points M1b, M5, m11).

Uses only data already in the repository:
  results/predictions.csv  -- per-email detector scores, original and paraphrased,
                              for the 97 paired phishing test e-mails (5 seeds, identical).

Computes, without any new training run or external data:
  * normality of the original phishing scores (skewness, excess kurtosis,
    Shapiro-Wilk, Anderson-Darling)  -> reviewer M5
  * a non-parametric (empirical) location-shift check: add the mean shift
    delta to every original score and recompute recall at the fixed threshold
    -> reviewer M5
  * margin-stratified result by quartile of the original score margin
    -> reviewer M1(b)
  * Clopper-Pearson one-sided 95% upper bound of the lost share over the
    correct denominator (e-mails detected in the original form) -> reviewer m11

Outputs:
  data/processed/revision_stats.csv
  reports/figures/fig4_qq_normality.(pdf|png)
  reports/figures/fig5_paired_shift.(pdf|png)
Run:  python scripts/06_revision_analysis.py
"""
from pathlib import Path
import csv
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "predictions.csv"
OUT_CSV = ROOT / "data" / "processed" / "revision_stats.csv"
FIGDIR = ROOT / "reports" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ---- load one seed (all seeds are identical: deterministic detector) ----
rows = list(csv.DictReader(PRED.open()))
seed = sorted({r["seed"] for r in rows})[0]
rows = [r for r in rows if r["seed"] == seed]

orig = {r["email_id"]: float(r["score"]) for r in rows if r["version"] == "original"}
para = {r["email_id"]: float(r["score"]) for r in rows if r["version"] == "paraphrased"}
ids = sorted(set(orig) & set(para))
so = np.array([orig[i] for i in ids])
sp = np.array([para[i] for i in ids])
n = len(ids)

# threshold fixed on original validation data (stored with the predictions)
# recover it from the repo's processed file to stay consistent
thr = None
pf = ROOT / "data" / "processed" / "predictions_flagged.csv"
if pf.exists():
    for r in csv.DictReader(pf.open()):
        thr = float(r["threshold"]); break
if thr is None:
    raise SystemExit("threshold not found in predictions_flagged.csv")

delta_i = sp - so
delta = float(delta_i.mean())
margin = so - thr

def recall_at(scores):
    return float((scores > thr).mean())

rec_orig = recall_at(so)
rec_para = recall_at(sp)

# ---- M5: normality of original scores ----
sk = float(stats.skew(so))
ku = float(stats.kurtosis(so))  # excess kurtosis (0 = normal)
W, p_sw = stats.shapiro(so)
ad = stats.anderson(so, dist="norm")
ad_stat = float(ad.statistic)
ad_crit_5 = float(ad.critical_values[list(ad.significance_level).index(5.0)]) \
    if 5.0 in list(ad.significance_level) else float("nan")

# ---- M5: empirical (non-parametric) shift model ----
rec_para_empirical = recall_at(so + delta)   # add mean shift to each original score
# Gaussian model for reference (as in the paper)
mu, sigma = float(so.mean()), float(so.std(ddof=1))
rec_orig_gauss = 1 - stats.norm.cdf((thr - mu) / sigma)
rec_para_gauss = 1 - stats.norm.cdf((thr - mu - delta) / sigma)

# ---- M1b: margin-stratified result ----
q = np.quantile(margin, [0.25, 0.5, 0.75])
labels = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
edges = [-np.inf, q[0], q[1], q[2], np.inf]
quart_rows = []
for k in range(4):
    sel = (margin > edges[k]) & (margin <= edges[k + 1])
    if k == 0:
        sel = margin <= edges[1]
    n_k = int(sel.sum())
    lost = int(((so[sel] > thr) & (sp[sel] <= thr)).sum())
    min_para_margin = float((sp[sel] - thr).min()) if n_k else float("nan")
    quart_rows.append((labels[k], n_k, lost, round(min_para_margin, 3)))

# ---- m11: Clopper-Pearson one-sided upper bound over correct denominator ----
def cp_upper(x, m, conf=0.95):
    # one-sided upper 95% bound for a binomial proportion with x successes in m
    if x == m:
        return 1.0
    return float(stats.beta.ppf(conf, x + 1, m - x))

n_detected_orig = int((so > thr).sum())   # only these can be lost
bound_over_detected = cp_upper(0, n_detected_orig)
bound_over_all = cp_upper(0, n)

# ---- write stats csv ----
with OUT_CSV.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "value"])
    w.writerow(["n_pairs", n])
    w.writerow(["threshold", round(thr, 6)])
    w.writerow(["delta_mean", round(delta, 4)])
    w.writerow(["recall_orig_measured", round(rec_orig, 4)])
    w.writerow(["recall_para_measured", round(rec_para, 4)])
    w.writerow(["--- normality (original scores) ---", ""])
    w.writerow(["skewness", round(sk, 3)])
    w.writerow(["excess_kurtosis", round(ku, 3)])
    w.writerow(["shapiro_W", round(float(W), 4)])
    w.writerow(["shapiro_p", round(float(p_sw), 4)])
    w.writerow(["anderson_stat", round(ad_stat, 3)])
    w.writerow(["anderson_crit_5pct", round(ad_crit_5, 3)])
    w.writerow(["--- shift models ---", ""])
    w.writerow(["recall_para_empirical_shift", round(rec_para_empirical, 4)])
    w.writerow(["recall_orig_gaussian", round(float(rec_orig_gauss), 4)])
    w.writerow(["recall_para_gaussian", round(float(rec_para_gauss), 4)])
    w.writerow(["abs_error_pp_gaussian", round(abs(rec_para_gauss - rec_para) * 100, 2)])
    w.writerow(["abs_error_pp_empirical", round(abs(rec_para_empirical - rec_para) * 100, 2)])
    w.writerow(["--- margin quartiles (M1b) ---", "label|n|lost|min_para_margin"])
    for lab, n_k, lost, mn in quart_rows:
        w.writerow([lab, f"{n_k}|{lost}|{mn}"])
    w.writerow(["--- lost-share bound (m11) ---", ""])
    w.writerow(["n_detected_in_original", n_detected_orig])
    w.writerow(["cp_upper95_over_detected", round(bound_over_detected * 100, 2)])
    w.writerow(["cp_upper95_over_all97", round(bound_over_all * 100, 2)])

# ---- figure 4: Q-Q plot of original scores ----
fig, ax = plt.subplots(figsize=(3.4, 3.0))
stats.probplot(so, dist="norm", plot=ax)
ax.set_title("")
ax.set_xlabel("Theoretical normal quantiles")
ax.set_ylabel("Original detector score")
fig.tight_layout()
fig.savefig(FIGDIR / "fig4_qq_normality.pdf")
fig.savefig(FIGDIR / "fig4_qq_normality.png", dpi=200)
plt.close(fig)

# ---- figure 5: paired shift (one line per e-mail, original -> paraphrased margin) ----
fig, ax = plt.subplots(figsize=(3.4, 3.0))
order = np.argsort(margin)
for j in order:
    ax.plot([0, 1], [margin[j], sp[j] - thr], color="0.6", linewidth=0.5, alpha=0.6)
ax.axhline(0, color="k", linewidth=0.8)
ax.scatter(np.zeros(n), margin, s=8, color="C0", label="original", zorder=3)
ax.scatter(np.ones(n), sp - thr, s=8, color="C1", label="paraphrased", zorder=3)
ax.set_xticks([0, 1]); ax.set_xticklabels(["original", "paraphrased"])
ax.set_ylabel("Score margin (score - threshold)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGDIR / "fig5_paired_shift.pdf")
fig.savefig(FIGDIR / "fig5_paired_shift.png", dpi=200)
plt.close(fig)

# ---- console summary ----
print(f"n={n}  seed={seed}  threshold={thr:.4f}")
print(f"recall orig/para measured: {rec_orig:.4f} / {rec_para:.4f}  delta={delta:.4f}")
print(f"skew={sk:.3f}  excess_kurtosis={ku:.3f}  Shapiro W={W:.4f} p={p_sw:.4f}")
print(f"Anderson A2={ad_stat:.3f} (5% crit {ad_crit_5:.3f})")
print(f"empirical-shift recall_para={rec_para_empirical:.4f} "
      f"(err {abs(rec_para_empirical-rec_para)*100:.2f} pp)")
print(f"gaussian recall orig/para={rec_orig_gauss:.4f}/{rec_para_gauss:.4f} "
      f"(err {abs(rec_para_gauss-rec_para)*100:.2f} pp)")
print("margin quartiles (label, n, lost, min_para_margin):")
for r in quart_rows:
    print("  ", r)
print(f"n detected in original = {n_detected_orig}")
print(f"CP upper95 over detected(95) = {bound_over_detected*100:.2f}%  "
      f"over all(97) = {bound_over_all*100:.2f}%")
