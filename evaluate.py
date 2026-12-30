"""Does a classifier chain beat independent models here?

Same XGBoost settings for both, 20 random train/test splits of the synthetic
cohort. Writes results/evaluation.json and results/auc_difference.png.
Run: python evaluate.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import hamming_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import ClassifierChain
from xgboost import XGBClassifier

from generate_data import generate_cohort
from main import DISEASES, FEATURES, XGB_PARAMS

N_SPLITS = 20


def evaluate(n_splits=N_SPLITS):
    """Return the summary, and the AUC differences as [split, disease]."""
    df = generate_cohort(n=2000)
    X, y = df[FEATURES].values, df[DISEASES].values
    k = len(DISEASES)
    auc = {"independent": [], "chain": []}
    ham = {"independent": [], "chain": []}
    for seed in range(n_splits):
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=seed,
                                          stratify=y[:, 0])
        model = XGBClassifier(**XGB_PARAMS, random_state=seed)
        proba = {
            "independent": np.column_stack([
                XGBClassifier(**XGB_PARAMS, random_state=seed).fit(Xa, ya[:, i]).predict_proba(Xb)[:, 1]
                for i in range(k)]),
            "chain": ClassifierChain(model, order=list(range(k))).fit(Xa, ya).predict_proba(Xb),
        }
        for name, p in proba.items():
            auc[name].append([roc_auc_score(yb[:, i], p[:, i]) for i in range(k)])
            ham[name].append(hamming_loss(yb, p > 0.5))
    a = {n: np.array(v) for n, v in auc.items()}
    diff = a["chain"] - a["independent"]
    out = {"n_patients": len(df), "n_splits": n_splits, "data": "synthetic",
           "auc": {n: dict(zip(DISEASES, v.mean(0).round(4).tolist())) for n, v in a.items()},
           "auc_difference_mean": dict(zip(DISEASES, diff.mean(0).round(4).tolist())),
           "auc_difference_sd": dict(zip(DISEASES, diff.std(0, ddof=1).round(4).tolist())),
           "hamming_loss": {n: round(float(np.mean(v)), 4) for n, v in ham.items()}}
    return out, diff


def main():
    out, diff = evaluate()
    k = len(DISEASES)
    os.makedirs("results", exist_ok=True)
    with open("results/evaluation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i in range(k):
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, N_SPLITS)
        ax.scatter(diff[:, i], i + jitter, s=20, color="#8c959f", alpha=0.7, lw=0)
        ax.plot([diff[:, i].mean()] * 2, [i - 0.27, i + 0.27], color="#b8730a", lw=3)
    ax.axvline(0, color="#1f2328", lw=1)
    ax.set_yticks(range(k), DISEASES)
    ax.invert_yaxis()
    ax.set_xlabel("AUC of the chain minus AUC of independent models")
    ax.set_title("The chain does not help on this data", loc="left", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig("results/auc_difference.png", dpi=170)


if __name__ == "__main__":
    main()
