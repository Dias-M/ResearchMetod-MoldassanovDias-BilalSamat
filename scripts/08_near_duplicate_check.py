"""Sensitivity check for near-duplicates across the split (reviewer point M7).

The 120-letter signature only removes e-mails that share their opening. Here every
training and validation e-mail whose TF-IDF cosine to any of the 97 paired test
e-mails (original text) is at or above a cut-off is removed, the detector is
retrained, the threshold is recomputed and the same 97 pairs are scored again.

Output: data/processed/final_near_duplicates.csv
Run after scripts/00, 02:  python scripts/08_near_duplicate_check.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta, binom
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phishrobust.metrics import threshold_at_fpr  # noqa: E402
from phishrobust.models import TfidfLR  # noqa: E402

PROC = ROOT / "data" / "processed"
df = pd.read_csv(PROC / "emails.csv")
para = pd.read_csv(PROC / "paraphrases.csv").set_index("id")["text_para"]
train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
pairs = test[(test.label == 1) & test.id.isin(para.index)]
ham = test[test.label == 0]

vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True).fit(train.text)
P = vec.transform(pairs.text)
near_tr = (vec.transform(train.text) @ P.T).max(axis=1).toarray().ravel()
near_va = (vec.transform(val.text) @ P.T).max(axis=1).toarray().ravel()
best = (P @ vec.transform(train.text).T).max(axis=1).toarray().ravel()

rows = []
for cut in (None, 0.9, 0.8, 0.7, 0.5):
    keep = np.ones(len(train), bool) if cut is None else near_tr < cut
    keep_v = np.ones(len(val), bool) if cut is None else near_va < cut
    tr, va = train[keep], val[keep_v]
    det = TfidfLR(seed=42)
    det.fit(tr.text, tr.label)
    vh = det.score(va[va.label == 0].text)
    so, sp = np.asarray(det.score(pairs.text)), np.asarray(det.score(pairs.id.map(para)))
    sh = np.asarray(det.score(ham.text))
    for a in (0.01, 0.001):
        t = threshold_at_fpr(vh, a)
        o, p = so > t, sp > t
        b, c = int((o & ~p).sum()), int((~o & p).sum())
        rows.append(dict(
            cosine_cutoff="none" if cut is None else cut,
            pairs_with_near_dup=0 if cut is None else int((best >= cut).sum()),
            train_removed=int((~keep).sum()), train_phish_left=int((tr.label == 1).sum()),
            target_fpr=a, realised_fpr=round(float((sh > t).mean()), 5),
            det_orig=int(o.sum()), det_para=int(p.sum()),
            recall_orig=round(float(o.mean()), 4), recall_para=round(float(p.mean()), 4),
            b_lost=b, c_gained=c,
            mcnemar_one_sided_p=round(float(binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0, 4),
            lost_share_cp_upper95_pct=round(100 * float(beta.ppf(0.95, b + 1, o.sum() - b)), 2),
            delta=round(float((sp - so).mean()), 3),
            median_margin=round(float(np.median(so - t)), 3)))
out = pd.DataFrame(rows)
out.to_csv(PROC / "final_near_duplicates.csv", index=False)
print(out.to_string())
