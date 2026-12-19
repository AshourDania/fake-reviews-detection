"""Export a compact TF-IDF + Logistic Regression model to JSON so the demo can run
fully in the browser (no server). Keeps the top-K features by |coefficient| and
re-fits on them, then checks the JS-equivalent scoring in Python."""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import evaluate
from preprocess import clean

ROOT = Path(__file__).resolve().parents[1]
K = 30000
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def js_like_score(text, vocab, idf, coef, intercept):
    toks = TOKEN.findall(clean(text))
    grams = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    tf = Counter(g for g in grams if g in vocab)
    w = {g: (1 + math.log(c)) * idf[vocab[g]] for g, c in tf.items()}
    norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
    z = intercept + sum(v / norm * coef[vocab[g]] for g, v in w.items())
    return 1 / (1 + math.exp(-z))


def main():
    df = pd.read_parquet(ROOT / "data" / "processed.parquet")
    trva, te = df[df.split != "test"], df[df.split == "test"]
    col = "preprocessed_review"
    full = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = full.fit_transform(trva[col])
    lr = LogisticRegression(alpha=0.25, max_iter=3000).fit(X, trva.target)
    keep = np.argsort(-np.abs(lr.coef_[0]))[:K]
    terms = full.get_feature_names_out()[keep]

    small = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, vocabulary=sorted(terms))
    small.fit(trva[col])
    # use idf from the full vectorizer for stability
    idf_full = dict(zip(full.get_feature_names_out(), full.idf_))
    vocab = small.vocabulary_
    idf = np.array([idf_full[t] for t, _ in sorted(vocab.items(), key=lambda x: x[1])])
    small.idf_ = idf
    lr2 = LogisticRegression(alpha=0.25, max_iter=3000).fit(small.transform(trva[col]), trva.target)
    coef, b = lr2.coef_[0], float(lr2.intercept_[0])

    prob = np.array([js_like_score(t, vocab, idf, coef, b) for t in te["text"]])
    m = evaluate.compute(te.target, (prob >= 0.5).astype(int), prob)
    print("browser model (JS-equivalent scoring) test:", m)
    evaluate.save("browser_logreg", m, {"family": "classical", "display_name": f"TF-IDF + LogReg (browser, top {K:,} features)", "text_column": col})

    terms_by_idx = [None] * len(vocab)
    for t, i in vocab.items():
        terms_by_idx[i] = t
    out = {
        "intercept": round(b, 5),
        "terms": terms_by_idx,
        "idf": [round(float(v), 4) for v in idf],
        "coef": [round(float(v), 4) for v in coef],
    }
    path = ROOT / "models" / "browser_model.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", path, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
