"""
Label-contaminated binary classification.
Compare plain logistic, residual screening, IPOD-logistic (sparse logit shift).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from ipod import IPODLogistic

ROOT = Path(__file__).resolve().parent
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def make_label_noise_data(
    n=300,
    p=25,
    flip_ratio=0.15,
    seed=42,
):
    rng = np.random.default_rng(seed)

    beta_true = rng.normal(scale=0.8, size=p)
    X = rng.normal(size=(n, p))
    X = StandardScaler().fit_transform(X)

    logit = X @ beta_true
    p_clean = 1.0 / (1.0 + np.exp(-logit))
    y_clean = rng.binomial(1, p_clean).astype(float)

    n_flip = int(n * flip_ratio)
    flip_idx = rng.choice(n, size=n_flip, replace=False)
    y = y_clean.copy()
    y[flip_idx] = 1.0 - y[flip_idx]

    contam_mask = np.zeros(n, dtype=int)
    contam_mask[flip_idx] = 1

    return X, y, y_clean, beta_true, contam_mask


def contamination_metrics(detected_idx, true_mask):
    pred_mask = np.zeros_like(true_mask)
    pred_mask[detected_idx] = 1
    return {
        "detect_precision": precision_score(true_mask, pred_mask, zero_division=0),
        "detect_recall": recall_score(true_mask, pred_mask, zero_division=0),
        "detect_f1": f1_score(true_mask, pred_mask, zero_division=0),
        "n_flagged": int(pred_mask.sum()),
    }


def main():
    X, y, y_clean, beta_true, contam_mask = make_label_noise_data()
    lam_gamma = 0.35
    rows = []

    logit = LogisticRegression(
        max_iter=2000,
        C=1.0,
        solver="lbfgs",
    ).fit(X, y)
    proba = logit.predict_proba(X)[:, 1]
    resid = np.abs(y - proba)
    thr = 0.5
    det = np.flatnonzero(resid > thr)
    rows.append(
        {
            "method": "Logistic",
            "test_acc_noisy": accuracy_score(y, logit.predict(X)),
            "test_acc_clean": accuracy_score(y_clean, logit.predict(X)),
            "auc_clean": roc_auc_score(y_clean, proba),
            "beta_error": np.linalg.norm(logit.coef_.ravel() - beta_true),
            **contamination_metrics(det, contam_mask),
        }
    )

    hard = IPODLogistic(lam_gamma=lam_gamma, threshold="hard").fit(X, y)
    hard_proba = hard.predict_proba(X)
    hard_resid = np.abs(y - hard_proba)
    rows.append(
        {
            "method": "IPOD-Logistic (hard)",
            "test_acc_noisy": accuracy_score(y, hard.predict(X)),
            "test_acc_clean": accuracy_score(y_clean, hard.predict(X)),
            "auc_clean": roc_auc_score(y_clean, hard_proba),
            "beta_error": np.linalg.norm(hard.beta_ - beta_true),
            "n_iter": hard.n_iter_,
            **contamination_metrics(hard.detect_contaminated(), contam_mask),
        }
    )

    soft = IPODLogistic(lam_gamma=lam_gamma, threshold="soft").fit(X, y)
    soft_proba = soft.predict_proba(X)
    rows.append(
        {
            "method": "IPOD-Logistic (soft)",
            "test_acc_noisy": accuracy_score(y, soft.predict(X)),
            "test_acc_clean": accuracy_score(y_clean, soft.predict(X)),
            "auc_clean": roc_auc_score(y_clean, soft_proba),
            "beta_error": np.linalg.norm(soft.beta_ - beta_true),
            "n_iter": soft.n_iter_,
            **contamination_metrics(soft.detect_contaminated(), contam_mask),
        }
    )

    df = pd.DataFrame(rows)
    print("\n=== Label contamination (n=300, flip=15%, seed=42) ===")
    print(df.to_string(index=False))
    df.to_csv(ROOT / "results_classification.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    methods = df["method"].tolist()
    colors = ["#7f7f7f", "#d62728", "#1f77b4"]

    axes[0].bar(methods, df["detect_f1"], color=colors, edgecolor="k", lw=0.6)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Flag flipped labels (F1)")
    axes[0].tick_params(axis="x", rotation=12)

    axes[1].bar(methods, df["test_acc_clean"], color=colors, edgecolor="k", lw=0.6)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Accuracy vs clean labels")
    axes[1].tick_params(axis="x", rotation=12)

    fig.suptitle("Classification under 15% label noise", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "classification_compare.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.stem(np.arange(len(hard.gamma_)), hard.gamma_, linefmt="C0-", markerfmt="C0o", basefmt=" ")
    ax.scatter(
        np.flatnonzero(contam_mask),
        hard.gamma_[contam_mask == 1],
        marker="x",
        s=80,
        c="crimson",
        label="True flipped labels",
        zorder=5,
    )
    ax.set_xlabel("Sample index")
    ax.set_ylabel(r"$\hat{\gamma}$ (logit shift)")
    ax.set_title("IPOD-Logistic: sparse sample-level correction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "classification_gamma.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(proba, resid, alpha=0.5, s=24, label="Logistic |y-p|")
    ax.scatter(
        hard_proba,
        hard_resid,
        alpha=0.5,
        s=24,
        label="IPOD-Logistic |y-p|",
    )
    ax.scatter(
        proba[contam_mask == 1],
        resid[contam_mask == 1],
        marker="x",
        s=70,
        c="crimson",
        label="Flipped",
        zorder=5,
    )
    ax.axhline(thr, color="gray", ls="--", lw=0.8, label="Screen threshold 0.5")
    ax.set_xlabel("Predicted P(y=1)")
    ax.set_ylabel("|y - p|")
    ax.set_title("Residual map: logistic vs IPOD")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "classification_residual.png", dpi=200)
    plt.close(fig)

    print(f"\nSaved: results_classification.csv, plots/classification_*.png")


if __name__ == "__main__":
    main()
