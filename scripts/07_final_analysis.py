"""Final-revision analysis for P682 (reviewer points M1a, M1b, M4, M5, M6, m11).

Reuses the project's own modules (phishrobust.data / models / metrics) and the
rebuilt corpus (data/processed/emails.csv) plus the paraphrases
(data/processed/paraphrases.csv). One consistent run produces every number.

Outputs (data/processed/):
  final_baseline.csv        baseline recall / delta / margin (sanity vs paper)
  final_operating_points.csv  recall at FPR 1% and 0.1% (M1a)
  final_recall_fpr_curve.csv  recall-FPR curve, both conditions (M1a)
  final_seed_spread.csv      recall / delta across 5 splits (M6)
  final_paraphrase_quality.csv  per-pair lexical + cosine similarity (M4)
  final_paraphrase_quality_summary.csv
Figures (reports/figures/):
  fig6_recall_fpr_curve.(pdf|png)
  fig7_paraphrase_similarity.(pdf|png)
Run after 00_build_corpus + 02_prepare_data:
  python scripts/07_final_analysis.py
"""
import sys
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402
from phishrobust.models import TfidfLR  # noqa: E402
from phishrobust.metrics import threshold_at_fpr, evaluate  # noqa: E402
from phishrobust.data import prepare, assign_splits  # noqa: E402

PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TARGET_MAIN = 0.01
TARGET_STRICT = 0.001
SEEDS = [42, 43, 44, 45, 46]

# ---------------------------------------------------------------- load corpus
df = pd.read_csv(PROC / "emails.csv")
para = pd.read_csv(PROC / "paraphrases.csv")
para = para[para.ok.astype(bool)].set_index("id")["text_para"]

train = df[df.split == "train"]
val = df[df.split == "val"]
test = df[df.split == "test"]
val_ham = val[val.label == 0]
test_ham = test[test.label == 0]

# the matched pairs: test phishing whose id has a paraphrase
pairs = test[(test.label == 1) & test.id.isin(para.index)].copy()
pairs["text_para"] = pairs.id.map(para)
n_pairs = len(pairs)
print(f"corpus: train={len(train)} val={len(val)} test_ham={len(test_ham)} "
      f"matched_pairs={n_pairs}")


def fit_detector(train_df, seed=42):
    det = TfidfLR(seed=seed)
    det.fit(train_df.text, train_df.label)
    return det


def recall_on(scores, thr):
    return float((np.asarray(scores) > thr).mean())


# ---------------------------------------------------------------- baseline (seed 42)
det = fit_detector(train, 42)
val_ham_s = det.score(val_ham.text)
thr1 = threshold_at_fpr(val_ham_s, TARGET_MAIN)
s_orig = det.score(pairs.text)
s_para = det.score(pairs.text_para)
delta = float((s_para - s_orig).mean())
margin = s_orig - thr1
rec_o = recall_on(s_orig, thr1)
rec_p = recall_on(s_para, thr1)
with (PROC / "final_baseline.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "value"])
    for k, v in [("n_pairs", n_pairs), ("threshold_fpr1", round(thr1, 4)),
                 ("recall_orig", round(rec_o, 4)), ("recall_para", round(rec_p, 4)),
                 ("delta_mean", round(delta, 4)), ("median_margin", round(float(np.median(margin)), 4))]:
        w.writerow([k, v])
print(f"baseline: thr={thr1:.4f} recall {rec_o:.4f}/{rec_p:.4f} delta={delta:.4f} "
      f"median_margin={np.median(margin):.4f}")

# per-email fresh scores (for reproducibility of M1b/M5 on this exact run)
pd.DataFrame({"id": pairs.id.values, "score_orig": s_orig, "score_para": s_para,
              "margin_orig": margin, "detected_orig": (s_orig > thr1).astype(int),
              "detected_para": (s_para > thr1).astype(int)}).to_csv(
    PROC / "final_scores.csv", index=False)

# ---- M5: normality + shift models on the fresh scores ----
from scipy import stats as _st
sk = float(_st.skew(s_orig)); ku = float(_st.kurtosis(s_orig))
W, p_sw = _st.shapiro(s_orig)
ad = _st.anderson(s_orig, dist="norm")
ad_stat = float(ad.statistic); ad_c5 = float(ad.critical_values[list(ad.significance_level).index(5.0)])
rec_emp = recall_on(s_orig + delta, thr1)           # empirical shift
mu_, sg_ = float(s_orig.mean()), float(s_orig.std(ddof=1))
rec_g_o = float(1 - _st.norm.cdf((thr1 - mu_) / sg_))
rec_g_p = float(1 - _st.norm.cdf((thr1 - mu_ - delta) / sg_))
_rng = np.random.default_rng(0); _d = s_para - s_orig
_bs = [_d[_rng.integers(0, len(_d), len(_d))].mean() for _ in range(10000)]
ci = np.quantile(_bs, [.025, .975]); sdr = float(s_para.std(ddof=1) / s_orig.std(ddof=1))
be = float((thr1 - mu_) - sg_ * _st.norm.ppf(1 - (rec_g_o - 0.02)))   # uses the MODELLED recall
print(f"delta CI={ci.round(3)} sd_ratio={sdr:.3f} breakeven_2pp={be:.3f}")
# margin quartiles (M1b)
qedge = np.quantile(margin, [0.25, 0.5, 0.75])
qlab = ["Q1_low", "Q2", "Q3", "Q4_high"]; qrows = []
for k in range(4):
    sel = (margin <= qedge[0]) if k == 0 else (margin > qedge[k-1]) & (margin <= (qedge[k] if k < 3 else np.inf))
    nk = int(sel.sum()); lost = int(((s_orig[sel] > thr1) & (s_para[sel] <= thr1)).sum())
    mn = float((s_para[sel] - thr1).min()) if nk else float("nan")
    qrows.append((qlab[k], nk, lost, round(mn, 3)))
# Clopper-Pearson over detected-in-original (m11)
n_det = int((s_orig > thr1).sum())
cp95 = 1.0 if n_det == 0 else float(_st.beta.ppf(0.95, 1, n_det))
with (PROC / "final_model_check.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "value"])
    for k, v in [("skewness", round(sk, 3)), ("excess_kurtosis", round(ku, 3)),
                 ("shapiro_W", round(float(W), 4)), ("shapiro_p", round(float(p_sw), 4)),
                 ("anderson_A2", round(ad_stat, 3)), ("anderson_crit_5pct", round(ad_c5, 3)),
                 ("recall_para_empirical", round(rec_emp, 4)),
                 ("recall_orig_gaussian", round(rec_g_o, 4)), ("recall_para_gaussian", round(rec_g_p, 4)),
                 ("gaussian_abs_error_pp", round(abs(rec_g_p - rec_p) * 100, 2)),
                 ("delta_ci_lo", round(float(ci[0]), 3)), ("delta_ci_hi", round(float(ci[1]), 3)),
                 ("sd_ratio_para_orig", round(sdr, 3)), ("breakeven_shift_2pp", round(be, 3)),
                 ("n_detected_original", n_det), ("cp_upper95_over_detected_pct", round(cp95 * 100, 2))]:
        w.writerow([k, v])
    for lab, nk, lost, mn in qrows:
        w.writerow([f"quartile_{lab}", f"n={nk}|lost={lost}|min_para_margin={mn}"])
print(f"normality: skew={sk:.3f} kurt={ku:.3f} ShapiroW={W:.4f} p={p_sw:.4f} A2={ad_stat:.3f}")
print(f"empirical recall_para={rec_emp:.4f}  gaussian o/p={rec_g_o:.4f}/{rec_g_p:.4f}")
print(f"quartiles: {qrows}")
print(f"n_detected_orig={n_det}  CP95_over_detected={cp95*100:.2f}%")

# ---------------------------------------------------------------- M1a: operating points + curve
test_ham_s = det.score(test_ham.text)
rows = []
for name, tgt in [("FPR 1%", TARGET_MAIN), ("FPR 0.1%", TARGET_STRICT)]:
    t = threshold_at_fpr(val_ham_s, tgt)
    realised = float((test_ham_s > t).mean())
    from scipy.stats import binom, beta
    o_, p_ = s_orig > t, s_para > t
    b_, c_ = int((o_ & ~p_).sum()), int((~o_ & p_).sum())
    pval = float(binom.sf(b_ - 1, b_ + c_, 0.5)) if b_ + c_ else 1.0
    nd = int(o_.sum())
    rows.append((name, tgt, round(t, 4), round(recall_on(s_orig, t), 4),
                 round(recall_on(s_para, t), 4), round(realised, 5), nd, int(p_.sum()), b_, c_,
                 round(pval, 4), round(100 * float(beta.ppf(0.95, b_ + 1, nd - b_)), 2)))
with (PROC / "final_operating_points.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["operating_point", "target_fpr", "threshold",
                                   "recall_orig", "recall_para", "realised_test_fpr", "n_det_orig",
                                   "n_det_para", "b_lost", "c_gained", "mcnemar_one_sided_p", "lost_share_cp_upper95_pct"])
    w.writerows(rows)
print("operating points:")
for r in rows:
    print("  ", r)

# full curve: sweep target FPR
grid = np.unique(np.concatenate([
    np.logspace(-3.3, -0.7, 25),            # ~0.0005 .. ~0.2
    [0.001, 0.005, 0.01, 0.02, 0.05]]))
curve = []
for tgt in grid:
    t = threshold_at_fpr(val_ham_s, float(tgt))
    curve.append((round(float(tgt), 5), round(float((test_ham_s > t).mean()), 5),
                  round(recall_on(s_orig, t), 5), round(recall_on(s_para, t), 5)))
with (PROC / "final_recall_fpr_curve.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["target_fpr", "realised_test_fpr", "recall_orig", "recall_para"])
    w.writerows(curve)

c = np.array([(r[0], r[2], r[3]) for r in curve], dtype=float)
order = np.argsort(c[:, 0])
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.plot(c[order, 0], c[order, 1], "-o", ms=3, label="original", color="C0")
ax.plot(c[order, 0], c[order, 2], "-s", ms=3, label="paraphrased", color="C1")
ax.set_xscale("log")
ax.set_xlabel("Target FPR (validation)")
ax.set_ylabel("Recall on the 97 phishing e-mails")
ax.axvline(0.01, color="0.7", lw=0.8, ls="--")
ax.axvline(0.001, color="0.7", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig6_recall_fpr_curve.pdf"); fig.savefig(FIG / "fig6_recall_fpr_curve.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- M6: spread across splits
# Hold the 97 matched ids out of train/val for every seed (no leakage), then
# re-split the rest, retrain, re-threshold, and score the fixed 97 pairs.
pair_ids = set(pairs.id)
pool = df[~df.id.isin(pair_ids)].copy()
spread = []
for seed in SEEDS:
    sp = assign_splits(pool, 0.70, 0.15, seed=seed)
    tr = sp[sp.split == "train"]
    vh = sp[(sp.split == "val") & (sp.label == 0)]
    d = fit_detector(tr, seed)
    t = threshold_at_fpr(d.score(vh.text), TARGET_MAIN)
    so = d.score(pairs.text); spa = d.score(pairs.text_para)
    spread.append((seed, round(t, 4), round(recall_on(so, t), 4),
                   round(recall_on(spa, t), 4),
                   round(recall_on(so, t) - recall_on(spa, t), 4),
                   round(float((spa - so).mean()), 4)))
with (PROC / "final_seed_spread.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "threshold", "recall_orig", "recall_para", "delta_recall", "score_shift"])
    w.writerows(spread)
arr = np.array([(r[2], r[3], r[4], r[5]) for r in spread], dtype=float)
print("seed spread (recall_orig, recall_para, delta_recall, score_shift):")
for r in spread:
    print("  ", r)
print(f"  recall_orig  mean={arr[:,0].mean():.4f} sd={arr[:,0].std(ddof=1):.4f} "
      f"min={arr[:,0].min():.4f} max={arr[:,0].max():.4f}")
print(f"  delta_recall mean={arr[:,2].mean():.4f} sd={arr[:,2].std(ddof=1):.4f}")

# ---------------------------------------------------------------- M4: paraphrase quality
def toks(t):
    import re
    return re.findall(r"[a-z0-9']+", str(t).lower())

def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0

def ngrams(x, n):
    return [tuple(x[i:i+n]) for i in range(len(x)-n+1)]

def bleu(ref, hyp, nmax=4):
    if not hyp:
        return 0.0
    ps = []
    for n in range(1, nmax+1):
        h = ngrams(hyp, n); r = ngrams(ref, n)
        if not h:
            ps.append(0.0); continue
        from collections import Counter
        rc = Counter(r); hc = Counter(h)
        overlap = sum(min(cnt, rc[g]) for g, cnt in hc.items())
        ps.append((overlap + 1) / (len(h) + 1))  # add-1 smoothing
    bp = 1.0 if len(hyp) > len(ref) else np.exp(1 - len(ref)/max(len(hyp), 1))
    return float(bp * np.exp(np.mean(np.log(ps))))

from sklearn.feature_extraction.text import TfidfVectorizer
texts_o = list(pairs.text); texts_p = list(pairs.text_para)
vec = TfidfVectorizer().fit(texts_o + texts_p)
Mo = vec.transform(texts_o); Mp = vec.transform(texts_p)
cos = np.asarray(Mo.multiply(Mp).sum(axis=1)).ravel() / (
    (np.sqrt(Mo.multiply(Mo).sum(axis=1)).A1) * (np.sqrt(Mp.multiply(Mp).sum(axis=1)).A1) + 1e-12)

q = []
for i, (_, row) in enumerate(pairs.iterrows()):
    to, tp = toks(row.text), toks(row.text_para)
    q.append((row.id, round(jaccard(to, tp), 3), round(bleu(to, tp), 3),
              round(len(tp)/max(len(to), 1), 3), round(float(cos[i]), 3)))
with (PROC / "final_paraphrase_quality.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "token_jaccard", "bleu", "len_ratio_tokens", "tfidf_cosine"])
    w.writerows(q)
qa = np.array([(r[1], r[2], r[4]) for r in q], dtype=float)

def stat(col):
    return (round(float(np.median(col)), 3), round(float(np.quantile(col, .25)), 3),
            round(float(np.quantile(col, .75)), 3), round(float(col.min()), 3), round(float(col.max()), 3))

with (PROC / "final_paraphrase_quality_summary.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["metric", "median", "q25", "q75", "min", "max"])
    w.writerow(["token_jaccard", *stat(qa[:, 0])])
    w.writerow(["bleu", *stat(qa[:, 1])])
    w.writerow(["tfidf_cosine", *stat(qa[:, 2])])
    w.writerow(["n_high_overlap_jaccard_gt_0.8", int((qa[:, 0] > 0.8).sum())])
    w.writerow(["n_low_cosine_lt_0.3", int((qa[:, 2] < 0.3).sum())])
print("paraphrase quality: jaccard median=%.3f  bleu median=%.3f  cosine median=%.3f"
      % (np.median(qa[:, 0]), np.median(qa[:, 1]), np.median(qa[:, 2])))

fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.boxplot([qa[:, 0], qa[:, 1], qa[:, 2]], tick_labels=["Jaccard", "BLEU", "cosine"], widths=0.6)
ax.set_ylabel("Original vs paraphrase similarity")
ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(FIG / "fig7_paraphrase_similarity.pdf"); fig.savefig(FIG / "fig7_paraphrase_similarity.png", dpi=200)
plt.close(fig)
print("done.")
