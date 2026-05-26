"""
High-dimensional sparse regression (p >> n) + vertical outliers.
Compare Lasso, Lasso+residual screening, Lasso-IPOD.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from ipod import IPODLasso

ROOT = Path(__file__).resolve().parent
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def make_highdim_data(
    n=80,
    p=200,
    s=12,
    outlier_ratio=0.12,
    outlier_scale=10.0,
    snr=3.0,
    seed=42,
):
    rng = np.random.default_rng(seed)

    beta_true = np.zeros(p)
    support = rng.choice(p, size=s, replace=False)
    signal = rng.normal(size=s)
    signal *= snr / np.linalg.norm(signal)
    beta_true[support] = signal

    X = rng.normal(size=(n, p))
    X = StandardScaler().fit_transform(X)
    noise = rng.normal(scale=1.0, size=n)
    y = X @ beta_true + noise

    n_out = int(n * outlier_ratio)
    outlier_idx = rng.choice(n, size=n_out, replace=False)
    y[outlier_idx] += rng.normal(scale=outlier_scale, size=n_out)

    outlier_mask = np.zeros(n, dtype=int)
    outlier_mask[outlier_idx] = 1

    return X, y, beta_true, outlier_mask, support


def support_metrics(beta_hat, beta_true, tol=1e-6):
    true_sup = np.abs(beta_true) > tol
    pred_sup = np.abs(beta_hat) > tol
    return {
        "support_precision": precision_score(true_sup, pred_sup, zero_division=0),
        "support_recall": recall_score(true_sup, pred_sup, zero_division=0),
        "support_f1": f1_score(true_sup, pred_sup, zero_division=0),
    }


def outlier_metrics(detected_idx, true_mask, beta_hat, beta_true):
    pred_mask = np.zeros_like(true_mask)
    pred_mask[detected_idx] = 1
    return {
        "outlier_precision": precision_score(true_mask, pred_mask, zero_division=0),
        "outlier_recall": recall_score(true_mask, pred_mask, zero_division=0),
        "outlier_f1": f1_score(true_mask, pred_mask, zero_division=0),
        "coef_error": np.linalg.norm(beta_hat - beta_true),
        "n_detected": int(pred_mask.sum()),
    }


def main():
    X, y, beta_true, outlier_mask, support = make_highdim_data()
    alpha = 0.12
    lam_gamma = 2.5
    rows = []

    lasso = Lasso(alpha=alpha, max_iter=8000).fit(X, y)
    lasso_resid = y - lasso.predict(X)
    lasso_thr = 2.5 * np.std(lasso_resid)
    lasso_det = np.flatnonzero(np.abs(lasso_resid) > lasso_thr)
    row = {"method": "Lasso"}
    row.update(support_metrics(lasso.coef_, beta_true))
    row.update(outlier_metrics(lasso_det, outlier_mask, lasso.coef_, beta_true))
    rows.append(row)

    ipod = IPODLasso(
        lam_gamma=lam_gamma,
        lasso_alpha=alpha,
        threshold="hard",
    ).fit(X, y)
    ipod_det = ipod.detect_outliers()
    row = {"method": "Lasso-IPOD (hard)"}
    row.update(support_metrics(ipod.beta_, beta_true))
    row.update(outlier_metrics(ipod_det, outlier_mask, ipod.beta_, beta_true))
    row["n_iter"] = ipod.n_iter_
    rows.append(row)

    soft_ipod = IPODLasso(
        lam_gamma=lam_gamma,
        lasso_alpha=alpha,
        threshold="soft",
    ).fit(X, y)
    soft_det = soft_ipod.detect_outliers()
    row = {"method": "Lasso-IPOD (soft)"}
    row.update(support_metrics(soft_ipod.beta_, beta_true))
    row.update(outlier_metrics(soft_det, outlier_mask, soft_ipod.beta_, beta_true))
    row["n_iter"] = soft_ipod.n_iter_
    rows.append(row)

    df = pd.DataFrame(rows)
    print("\n=== High-dimensional (n=80, p=200, s=12, seed=42) ===")
    print(df.to_string(index=False))
    df.to_csv(ROOT / "results_highdim.csv", index=False)

    methods = df["method"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))

    axes[0].bar(methods, df["coef_error"], color=["#7f7f7f", "#d62728", "#1f77b4"], edgecolor="k", lw=0.6)
    axes[0].set_title(r"$\|\hat{\beta}-\beta\|_2$")
    axes[0].tick_params(axis="x", rotation=12)

    axes[1].bar(methods, df["support_f1"], color=["#7f7f7f", "#d62728", "#1f77b4"], edgecolor="k", lw=0.6)
    axes[1].set_title("Support F1 (nonzero coef)")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=12)

    axes[2].bar(methods, df["outlier_f1"], color=["#7f7f7f", "#d62728", "#1f77b4"], edgecolor="k", lw=0.6)
    axes[2].set_title("Outlier detection F1")
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(axis="x", rotation=12)

    fig.suptitle("High-dim: Lasso vs Lasso-IPOD (p=200, n=80)", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "highdim_compare.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.stem(np.arange(len(ipod.gamma_)), ipod.gamma_, linefmt="C0-", markerfmt="C0o", basefmt=" ")
    ax.scatter(
        np.flatnonzero(outlier_mask),
        ipod.gamma_[outlier_mask == 1],
        marker="x",
        s=80,
        c="crimson",
        label="True vertical outliers",
        zorder=5,
    )
    ax.set_xlabel("Sample index")
    ax.set_ylabel(r"$\hat{\gamma}$ (Lasso-IPOD)")
    ax.set_title("Sparse mean-shift under p >> n")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "highdim_gamma.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    idx = np.argsort(np.abs(beta_true))[::-1][:30]
    ax.stem(idx, beta_true[idx], linefmt="C2-", markerfmt="C2o", basefmt=" ", label=r"True $\beta$ (top)")
    ax.stem(
        idx,
        ipod.beta_[idx],
        linefmt="C3-",
        markerfmt="C3s",
        basefmt=" ",
        label=r"$\hat{\beta}$ Lasso-IPOD",
    )
    ax.set_xlabel("Feature index (largest |beta|)")
    ax.set_ylabel("Coefficient")
    ax.set_title("Sparse coefficient recovery")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "highdim_coef.png", dpi=200)
    plt.close(fig)

    print(f"\nSaved: results_highdim.csv, plots/highdim_*.png")


if __name__ == "__main__":
    main()
