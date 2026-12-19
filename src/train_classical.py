"""Classical ML baselines on TF-IDF features + ablation over preprocessing variants.

The best pipeline is saved to models/tfidf_svm.joblib and served by the API.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import evaluate

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def main():
    df = pd.read_parquet(ROOT / "data" / "processed.parquet")
    tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])

    # --- Ablation: which preprocessing variant works best? (validation set, Linear SVM)
    ablation = {}
    for col in ["text", "preprocessed_review", "stemmed_review", "lemmatized_review"]:
        p = Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=0.5))]).fit(tr[col], tr.target)
        ablation[col] = round(float((p.predict(va[col]) == va.target).mean()), 4)
    print("ablation (val acc):", ablation)
    (ROOT / "reports" / "ablation_preprocessing.json").write_text(json.dumps(ablation, indent=2))
    col = max(ablation, key=ablation.get)
    print("using text column:", col)

    models = {
        "naive_bayes": ("Naive Bayes", MultinomialNB(alpha=0.1)),
        "logistic_regression": ("Logistic Regression", LogisticRegression(alpha=0.25, max_iter=3000)),
        "random_forest": ("Random Forest", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)),
        "linear_svm": ("Linear SVM", CalibratedClassifierCV(LinearSVC(C=0.5), cv=5)),
    }
    trva = pd.concat([tr, va])
    for key, (title, clf) in models.items():
        pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)]).fit(trva[col], trva.target)
        prob = pipe.predict_proba(te[col])[:, 1]
        pred = (prob >= 0.5).astype(int)
        m = evaluate.compute(te.target, pred, prob)
        print(f"{title:22s}", m)
        evaluate.save(key, m, {"family": "classical", "display_name": f"TF-IDF + {title}", "text_column": col})
        evaluate.plot_confusion(te.target, pred, key, f"TF-IDF + {title}")
        if key == "linear_svm":
            joblib.dump({"pipeline": pipe, "text_column": col}, MODELS / "tfidf_svm.joblib", compress=3)
        if key == "logistic_regression":
            joblib.dump({"pipeline": pipe, "text_column": col}, MODELS / "tfidf_logreg.joblib", compress=3)


if __name__ == "__main__":
    main()
