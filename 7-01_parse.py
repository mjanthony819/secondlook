import glob, json, os, re, csv
import xml.etree.ElementTree as ET
rows = []
for ds in ["sciEntsBank", "beetle"]:
    for split in ["train", "test-unseen-questions", "test-unseen-domains", "test-unseen-answers"]:
        for path in glob.glob(f"five/{ds}/{split}/**/*.xml", recursive=True):
            try:
                t = ET.parse(path).getroot()
            except Exception:
                continue
            q = (t.findtext("questionText") or "").strip()
            refs = [ (r.text or "").strip() for r in t.findall("./referenceAnswers/referenceAnswer") ]
            for sa in t.findall("./studentAnswers/studentAnswer"):
                ans = (sa.text or "").strip()
                lab = sa.get("accuracy")
                if not ans or not lab: continue
                rows.append({"dataset": ds, "split": split, "qid": t.get("id"), "question": q,
                             "reference": " | ".join(refs), "answer": ans, "label": lab})
with open("sra.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows))
from collections import Counter
for ds in ["sciEntsBank","beetle"]:
    for sp in ["train","test-unseen-questions","test-unseen-domains","test-unseen-answers"]:
        sub=[r for r in rows if r["dataset"]==ds and r["split"]==sp]
        if sub: print(ds, sp, len(sub), dict(Counter(r["label"] for r in sub)))
