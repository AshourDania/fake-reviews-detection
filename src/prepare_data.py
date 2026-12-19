"""Load the raw Kaggle CSV, run preprocessing, and write a fixed train/val/test split."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import clean, ensure_nltk, lemmatize, stem

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "fake_reviews_dataset.csv"
OUT = ROOT / "data" / "processed.parquet"
SEED = 42


def main() -> None:
    ensure_nltk()
    df = pd.read_csv(RAW)
    df = df.rename(columns={"text_": "text"}).drop_duplicates("text").reset_index(drop=True)
    # CG = computer generated (fake) -> 1, OR = original (real) -> 0
    df["target"] = (df["label"] == "CG").astype(int)

    df["preprocessed_review"] = df["text"].map(clean)
    df["stemmed_review"] = df["preprocessed_review"].map(stem)
    df["lemmatized_review"] = df["preprocessed_review"].map(lemmatize)
    df["n_words"] = df["text"].str.split().str.len()
    df["n_chars"] = df["text"].str.len()

    train, temp = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["target"], random_state=SEED)
    df["split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    df.to_parquet(OUT, index=False)
    print(df["split"].value_counts(), df.groupby("split")["target"].mean(), sep="\n")


if __name__ == "__main__":
    main()
