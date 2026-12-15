import csv, json, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import re

LABELS3 = ["correct", "partially_correct_incomplete", "incorrect"]
MAP3 = {"correct": 0, "partially_correct_incomplete": 1, "contradictory": 2, "irrelevant": 2, "non_domain": 2}
rows = list(csv.DictReader(open("/downloads/sra/sra.csv", encoding="utf-8")))
NEG = ["not", "no", "never", "none", "cannot", "can't", "don't", "doesn't", "isn't", "won't", "without"]

def toks(s): return re.findall(r"[a-z0-9']+", s.lower())

def feats(r):
    a, q, ref = r["answer"], r["question"], r["reference"]
    at, qt, rt = set(toks(a)), set(toks(q)), set(toks(ref))
    return [len(at & rt)/max(1,len(at|rt)), len(at & rt)/max(1,len(at)), len(at & qt)/max(1,len(at)),
            np.log1p(len(toks(a))), np.log1p(len(toks(ref))), 1.0 if any(t in NEG for t in toks(a)) else 0.0]

ds = "beetle"
tr = [r for r in rows if r["split"] == "train" and r["dataset"] == ds]
ytr = np.array([MAP3[r["label"]] for r in tr])
ans = [r["answer"] for r in tr]; ctx = [r["question"] + " || " + r["reference"] for r in tr]
wv = TfidfVectorizer(ngram_range=(1,2), min_df=1, sublinear_tf=True, max_features=20000)
qv = TfidfVectorizer(ngram_range=(1,2), min_df=1, sublinear_tf=True, max_features=10000)
Xa = wv.fit_transform(ans); Xq = qv.fit_transform(ctx)
ntr = np.array([feats(r) for r in tr]); sc = StandardScaler().fit(ntr)
clf = LogisticRegression(max_iter=4000, C=8.0, class_weight="balanced").fit(
    hstack([Xa, Xq, csr_matrix(sc.transform(ntr))]).tocsr(), ytr)

te = [r for r in rows if r["split"] == "test-unseen-questions" and r["dataset"] == ds][:25]
out = []
for r in te:
    X = hstack([wv.transform([r["answer"]]), qv.transform([r["question"] + " || " + r["reference"]]),
                csr_matrix(sc.transform(np.array([feats(r)])))]).tocsr()
    p = clf.predict_proba(X)[0]
    out.append({"q": r["question"], "ref": r["reference"], "ans": r["answer"],
                "label": r["label"], "probs": [round(float(x), 6) for x in p]})
json.dump(out, open("/downloads/secondlook/testcases.json", "w"), indent=1)
print("wrote", len(out), "cases")
