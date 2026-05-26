"""
Synthetic linear regression with vertical outliers.
Compare OLS, Huber, Soft-IPOD, Hard-IPOD (She & Owen, 2011).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import f1_score, precision_score, recall_score

from ipod import IPOD

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def make_data(n=120, p=10, outlier_ratio=0.12, outlier_scale=10.0, seed=42):
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(n, p))
    beta_true = rng.normal(size=p)
    noise = rng.normal(scale=1.0, size=n)
    y = X @ beta_true + noise

    n_out = int(n * outlier_ratio)
    outlier_idx = rng.choice(n, size=n_out, replace=False)
    y[outlier_idx] += rng.normal(loc=0.0, scale=outlier_scale, size=n_out)

    outlier_mask = np.zeros(n, dtype=int)
    outlier_mask[outlier_idx] = 1

    return X, y, beta_true, outlier_mask


def evaluate_outlier_detection(name, detected_idx, true_mask, beta_hat, beta_true):
    pred_mask = np.zeros_like(true_mask)
    pred_mask[detected_idx] = 1

    return {
        "method": name,
        "precision": precision_score(true_mask, pred_mask, zero_division=0),
        "recall": recall_score(true_mask, pred_mask, zero_division=0),
        "f1": f1_score(true_mask, pred_mask, zero_division=0),
        "coef_error": np.linalg.norm(beta_hat - beta_true),
        "n_detected": int(pred_mask.sum()),
    }


def main():
    X, y, beta_true, true_mask = make_data()
    results = []

    ols = LinearRegression().fit(X, y)
    ols_resid = y - ols.predict(X)
    ols_threshold = 2.5 * np.std(ols_resid)
    ols_detected = np.flatnonzero(np.abs(ols_resid) > ols_threshold)
    results.append(
        evaluate_outlier_detection("OLS residual", ols_detected, true_mask, ols.coef_, beta_true)
    )

    huber = HuberRegressor().fit(X, y)
    huber_resid = y - huber.predict(X)
    huber_threshold = 2.5 * np.std(huber_resid)
    huber_detected = np.flatnonzero(np.abs(huber_resid) > huber_threshold)
    results.append(
        evaluate_outlier_detection("Huber residual", huber_detected, true_mask, huber.coef_, beta_true)
    )

    soft_ipod = IPOD(lam=2.5, threshold="soft").fit(X, y)
    soft_detected = soft_ipod.detect_outliers()
    results.append(
        evaluate_outlier_detection("Soft-IPOD", soft_detected, true_mask, soft_ipod.beta_, beta_true)
    )

    hard_ipod = IPOD(lam=2.5, threshold="hard").fit(X, y)
    hard_detected = hard_ipod.detect_outliers()
    results.append(
        evaluate_outlier_detection("Hard-IPOD", hard_detected, true_mask, hard_ipod.beta_, beta_true)
    )

    df = pd.DataFrame(results)
    print("\n=== Comparison (single replicate, seed=42) ===")
    print(df.to_string(index=False))
    print(f"\nHard-IPOD converged in {hard_ipod.n_iter_} iterations")
    print(f"Soft-IPOD converged in {soft_ipod.n_iter_} iterations")

    # Residual comparison
    hard_resid = y - hard_ipod.predict(X)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(np.arange(len(y)), ols_resid, label="OLS residual", alpha=0.7, s=28)
    ax.scatter(np.arange(len(y)), hard_resid, label="Hard-IPOD residual", alpha=0.7, s=28)
    ax.scatter(
        np.flatnonzero(true_mask),
        ols_resid[true_mask == 1],
        marker="x",
        s=80,
        c="crimson",
        label="True outliers",
        zorder=5,
    )
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Residual")
    ax.set_title("Residual comparison: OLS vs Hard-IPOD")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "residual_compare.png", dpi=200)
    plt.close(fig)

    # Sparse mean-shift gamma (Hard-IPOD)
    fig, ax = plt.subplots(figsize=(9, 5))
    markerline, stemlines, baseline = ax.stem(
        np.arange(len(hard_ipod.gamma_)), hard_ipod.gamma_, linefmt="C0-", markerfmt="C0o", basefmt=" "
    )
    plt.setp(stemlines, linewidth=1.2)
    ax.scatter(
        np.flatnonzero(true_mask),
        hard_ipod.gamma_[true_mask == 1],
        marker="x",
        s=80,
        c="crimson",
        label="True outliers",
        zorder=5,
    )
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Estimated mean-shift $\\hat{\\gamma}$")
    ax.set_title("Detected sparse mean-shift vector (Hard-IPOD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "outlier_detection.png", dpi=200)
    plt.close(fig)

    # Coefficient error bar chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    methods = df["method"].tolist()
    errors = df["coef_error"].tolist()
    colors = ["#7f7f7f", "#bcbd22", "#1f77b4", "#d62728"]
    bars = ax.bar(methods, errors, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_ylabel(r"$\|\hat{\beta} - \beta\|_2$")
    ax.set_title("Regression coefficient error")
    ax.tick_params(axis="x", rotation=15)
    for bar, err in zip(bars, errors):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{err:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "coef_error.png", dpi=200)
    plt.close(fig)

    df.to_csv(Path(__file__).resolve().parent / "results.csv", index=False)
    print(f"\nPlots saved to {PLOTS_DIR}")
    print("Results saved to results.csv")


if __name__ == "__main__":
    main()
