"""Shared evaluation helpers: metrics + confusion matrix figure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

import style

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
METRICS_FILE = REPORTS / "metrics.json"


def compute(y_true, y_pred, y_prob=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_prob is not None:
        m["roc_auc"] = roc_auc_score(y_true, y_prob)
    return {k: round(float(v), 4) for k, v in m.items()}


def plot_confusion(y_true, y_pred, name: str, title: str) -> None:
    style.apply()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    labels = ["Real (OR)", "Fake (CG)"]
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12,
                color="white" if v > cm.max() / 2 else style.TEXT)
    ax.set_title(title)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"cm_{name}.png"); plt.close(fig)


def save(name: str, metrics: dict, extra: dict | None = None) -> None:
    allm = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {}
    allm[name] = {**metrics, **(extra or {})}
    METRICS_FILE.write_text(json.dumps(allm, indent=2))
