import csv, json, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy.sparse import hstack, csr_matrix

LABELS3 = ["correct", "partially_correct_incomplete", "incorrect"]
MAP3 = {"correct": 0, "partially_correct_incomplete": 1, "contradictory": 2, "irrelevant": 2, "non_domain": 2}
rows = list(csv.DictReader(open("sra.csv", encoding="utf-8")))


def toks(s):
    return re.findall(r"[a-z0-9']+", s.lower())


NEG = {"not", "no", "never", "none", "cannot", "can't", "don't", "doesn't", "isn't", "won't", "without"}


def feats(r):
    a, q, ref = r["answer"], r["question"], r["reference"]
    at, qt, rt = set(toks(a)), set(toks(q)), set(toks(ref))
    return [len(at & rt) / max(1, len(at | rt)), len(at & rt) / max(1, len(at)),
            len(at & qt) / max(1, len(at)), np.log1p(len(toks(a))), np.log1p(len(toks(ref))),
            1.0 if any(t in NEG for t in toks(a)) else 0.0]


def build_model(train_rows, labels):
    ans = [r["answer"] for r in train_rows]
    ctx = [r["question"] + " || " + r["reference"] for r in train_rows]
    num = np.array([feats(r) for r in train_rows])
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=60000)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=60000)
    qv = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=30000)
    Xa = wv.fit_transform(ans); Xc = cv.fit_transform(ans); Xq = qv.fit_transform(ctx)
    sc = StandardScaler().fit(num)
    X = hstack([Xa, Xc, Xq, csr_matrix(sc.transform(num))]).tocsr()
    clf = LogisticRegression(max_iter=4000, C=8.0, class_weight="balanced").fit(X, labels)
    return dict(wv=wv, cv=cv, qv=qv, sc=sc, clf=clf)


def predict(m, rs):
    ans = [r["answer"] for r in rs]
    ctx = [r["question"] + " || " + r["reference"] for r in rs]
    num = np.array([feats(r) for r in rs])
    X = hstack([m["wv"].transform(ans), m["cv"].transform(ans), m["qv"].transform(ctx),
                csr_matrix(m["sc"].transform(num))]).tocsr()
    return m["clf"].predict(X), m["clf"].predict_proba(X)


out = {}
for ds in ["sciEntsBank", "beetle"]:
    tr = [r for r in rows if r["split"] == "train" and r["dataset"] == ds]
    te = [r for r in rows if r["split"] == "test-unseen-questions" and r["dataset"] == ds]
    ytr = np.array([MAP3[r["label"]] for r in tr]); yte = np.array([MAP3[r["label"]] for r in te])
    m = build_model(tr, ytr); p, pr = predict(m, te)
    acc = accuracy_score(yte, p); mf = f1_score(yte, p, average="macro")
    mx = pr.max(axis=1); curve = []
    for th in [0.0, 0.5, 0.6, 0.7, 0.8]:
        k = mx >= th
        curve.append({"threshold": th, "coverage": round(float(k.mean()), 3),
                      "accuracy_on_kept": round(float((p[k] == yte[k]).mean()), 3) if k.sum() else None})
    maj = np.full_like(yte, np.bincount(ytr).argmax())
    out[ds] = {"n_train": len(tr), "n_test": len(te), "classes": LABELS3,
               "accuracy": round(float(acc), 4), "macro_f1": round(float(mf), 4),
               "baseline_majority_acc": round(float(accuracy_score(yte, maj)), 4),
               "confusion": confusion_matrix(yte, p, labels=[0, 1, 2]).tolist(),
               "per_class_recall": {LABELS3[i]: round(float((p[yte == i] == i).mean()), 3) for i in range(3)},
               "abstention": curve}
    print(ds, "acc", out[ds]["accuracy"], "macroF1", out[ds]["macro_f1"], "maj", out[ds]["baseline_majority_acc"],
          "recall", out[ds]["per_class_recall"])
    print("  ", curve)
json.dump(out, open("metrics3.json", "w"), indent=1)
