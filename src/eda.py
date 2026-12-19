"""Exploratory analysis: reproduces the figures from the original presentation."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud

import style

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
style.apply()
LABELS = {0: "Real (OR)", 1: "Fake (CG)"}
COLORS = {0: style.REAL, 1: style.FAKE}


def bar_labels(ax, bars, fmt="{:,.0f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9, color=style.TEXT, xytext=(0, 3),
                    textcoords="offset points")


def main():
    df = pd.read_parquet(ROOT / "data" / "processed.parquet")
    stats = {}

    # 1. Label balance
    fig, ax = plt.subplots(figsize=(5, 3.6))
    counts = df["target"].value_counts().sort_index()
    bars = ax.bar([LABELS[i] for i in counts.index], counts.values,
                  color=[COLORS[i] for i in counts.index], width=0.55)
    bar_labels(ax, bars)
    ax.set_title("Reviews per label (balanced)")
    ax.set_ylabel("Reviews")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "label_balance.png"); plt.close(fig)

    # 2. Rating distribution by label
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ct = pd.crosstab(df["rating"], df["target"])
    x = np.arange(len(ct)); w = 0.38
    for i, t in enumerate([0, 1]):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), ct[t].values, w, color=COLORS[t], label=LABELS[t])
    ax.set_xticks(x, [f"{int(r)}★" for r in ct.index])
    ax.set_title("Star rating distribution: most reviews are 5★")
    ax.set_ylabel("Reviews"); ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "rating_distribution.png"); plt.close(fig)

    # 3. Review length by label
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bins = np.arange(0, 260, 10)
    for t in [0, 1]:
        ax.hist(df.loc[df.target == t, "n_words"].clip(upper=250), bins=bins, alpha=0.55,
                color=COLORS[t], label=LABELS[t], edgecolor="white", linewidth=0.6)
    ax.set_title("Review length (words)")
    ax.set_xlabel("Words per review (capped at 250)"); ax.set_ylabel("Reviews")
    ax.legend(frameon=False)
    fig.savefig(FIG / "length_distribution.png"); plt.close(fig)
    stats["length_by_label"] = df.groupby("target")["n_words"].describe().round(1).rename(index=LABELS).to_dict("index")

    # 4. Correlation between rating and text length
    corr = df[["n_words", "rating"]].rename(columns={"n_words": "review_length"}).corr()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks([0, 1], corr.columns); ax.set_yticks([0, 1], corr.columns)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.5 else style.TEXT, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Rating vs review length")
    fig.savefig(FIG / "correlation_rating_length.png"); plt.close(fig)
    stats["corr_rating_length"] = round(float(corr.iloc[0, 1]), 3)

    # 5. Word clouds (stopwords kept in modelling, but hidden here for readability)
    from wordcloud import STOPWORDS
    for t, name in [(0, "real"), (1, "fake"), (None, "all")]:
        text = " ".join(df["lemmatized_review"] if t is None else df.loc[df.target == t, "lemmatized_review"])
        wc = WordCloud(width=1000, height=500, background_color="white", stopwords=STOPWORDS,
                       colormap="viridis", max_words=150, random_state=42).generate(text)
        wc.to_file(FIG / f"wordcloud_{name}.png")

    # 6. Category breakdown
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cat = df["category"].str.replace("_5", "").str.replace("_", " ").value_counts().sort_values()
    ax.barh(cat.index, cat.values, color=style.REAL, height=0.6)
    ax.set_title("Reviews per product category"); ax.set_xlabel("Reviews")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "categories.png"); plt.close(fig)

    import json
    (ROOT / "reports" / "eda_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
