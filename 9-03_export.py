import csv, json, re, os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy.sparse import hstack, csr_matrix

LABELS3 = ["correct", "partially_correct_incomplete", "incorrect"]
MAP3 = {"correct": 0, "partially_correct_incomplete": 1, "contradictory": 2, "irrelevant": 2, "non_domain": 2}
rows = list(csv.DictReader(open("sra.csv", encoding="utf-8")))
NEG = ["not", "no", "never", "none", "cannot", "can't", "don't", "doesn't", "isn't", "won't", "without"]


def toks(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def feats(r):
    a, q, ref = r["answer"], r["question"], r["reference"]
    at, qt, rt = set(toks(a)), set(toks(q)), set(toks(ref))
    return [len(at & rt) / max(1, len(at | rt)), len(at & rt) / max(1, len(at)),
            len(at & qt) / max(1, len(at)), np.log1p(len(toks(a))), np.log1p(len(toks(ref))),
            1.0 if any(t in NEG for t in toks(a)) else 0.0]


def train_ds(ds):
    tr = [r for r in rows if r["split"] == "train" and r["dataset"] == ds]
    ytr = np.array([MAP3[r["label"]] for r in tr])
    ans = [r["answer"] for r in tr]
    ctx = [r["question"] + " || " + r["reference"] for r in tr]
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=20000)
    qv = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=10000)
    Xa = wv.fit_transform(ans); Xq = qv.fit_transform(ctx)
    ntr = np.array([feats(r) for r in tr]); sc = StandardScaler().fit(ntr)
    X = hstack([Xa, Xq, csr_matrix(sc.transform(ntr))]).tocsr()
    clf = LogisticRegression(max_iter=4000, C=8.0, class_weight="balanced").fit(X, ytr)
    return wv, qv, sc, clf


def evaluate(wv, qv, sc, clf, ds):
    te = [r for r in rows if r["split"] == "test-unseen-questions" and r["dataset"] == ds]
    yte = np.array([MAP3[r["label"]] for r in te])
    ans = [r["answer"] for r in te]; ctx = [r["question"] + " || " + r["reference"] for r in te]
    nte = np.array([feats(r) for r in te])
    X = hstack([wv.transform(ans), qv.transform(ctx), csr_matrix(sc.transform(nte))]).tocsr()
    p = clf.predict(X); pr = clf.predict_proba(X)
    mx = pr.max(axis=1)
    curve = []
    for th in [0.0, 0.5, 0.6, 0.7, 0.8]:
        k = mx >= th
        curve.append({"threshold": th, "coverage": round(float(k.mean()), 3),
                      "accuracy_on_kept": round(float((p[k] == yte[k]).mean()), 3) if k.sum() else None})
    maj = np.full_like(yte, np.bincount(np.array([MAP3[r["label"]] for r in rows if r["split"] == "train" and r["dataset"] == ds])).argmax())
    return {"n_test": len(te), "accuracy": round(float(accuracy_score(yte, p)), 4),
            "macro_f1": round(float(f1_score(yte, p, average="macro")), 4),
            "baseline_majority_acc": round(float(accuracy_score(yte, maj)), 4),
            "per_class_recall": {LABELS3[i]: round(float((p[yte == i] == i).mean()), 3) for i in range(3)},
            "confusion": confusion_matrix(yte, p, labels=[0, 1, 2]).tolist(),
            "abstention": curve}


def export(wv, qv, sc, clf, path):
    def vec(v):
        return {"vocab": {t: int(i) for t, i in v.vocabulary_.items()},
                "idf": [round(float(x), 4) for x in v.idf_]}
    model = {
        "classes": LABELS3,
        "answer": vec(wv), "context": vec(qv),
        "scaler_mean": [round(float(x), 5) for x in sc.mean_],
        "scaler_scale": [round(float(x), 5) for x in sc.scale_],
        "coef": [[round(float(x), 4) for x in row] for row in clf.coef_],
        "intercept": [round(float(x), 5) for x in clf.intercept_],
        "n_answer_features": len(wv.vocabulary_), "n_context_features": len(qv.vocabulary_),
        "negations": NEG,
    }
    json.dump(model, open(path, "w"), separators=(",", ":"))
    print(path, round(os.path.getsize(path) / 1e6, 2), "MB", "features", model["n_answer_features"], model["n_context_features"])


os.makedirs("out", exist_ok=True)
summary = {}
for ds in ["beetle", "sciEntsBank"]:
    wv, qv, sc, clf = train_ds(ds)
    summary[ds] = evaluate(wv, qv, sc, clf, ds)
    export(wv, qv, sc, clf, f"out/model-{ds}.json")
    print(ds, summary[ds]["accuracy"], summary[ds]["macro_f1"], summary[ds]["per_class_recall"], summary[ds]["abstention"])
json.dump({"labels": LABELS3, "datasets": summary,
           "source": "SemEval-2013 Task 7 (SciEntsBank, Beetle), 3-way mapping: correct / partially_correct_incomplete / incorrect (contradictory, irrelevant and non_domain folded into incorrect)",
           "split": "trained on the official train split, evaluated on the official test-unseen-questions split"},
          open("out/metrics.json", "w"), indent=1)
