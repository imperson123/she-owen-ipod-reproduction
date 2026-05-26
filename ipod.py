import numpy as np
from sklearn.linear_model import Lasso, LinearRegression


def soft_threshold(r, lam):
    """
    Soft thresholding:
    gamma_i = sign(r_i) * max(|r_i| - lambda, 0)
    """
    return np.sign(r) * np.maximum(np.abs(r) - lam, 0.0)


def hard_threshold(r, lam):
    """
    Hard thresholding:
    gamma_i = r_i if |r_i| > lambda else 0
    """
    return r * (np.abs(r) > lam)


class IPOD:
    """
    Simplified Theta-IPOD reproduction (She & Owen, 2011).

    Model:
        y = X beta + gamma + epsilon

    Alternating updates:
        1. beta <- LS fit on y - gamma
        2. residual r <- y - X beta
        3. gamma <- threshold(r, lambda)
    """

    def __init__(self, lam=2.5, threshold="hard", max_iter=100, tol=1e-6):
        self.lam = lam
        self.threshold = threshold
        self.max_iter = max_iter
        self.tol = tol
        self.beta_ = None
        self.gamma_ = None
        self.intercept_ = None
        self.n_iter_ = 0

    def _threshold(self, r):
        if self.threshold == "hard":
            return hard_threshold(r, self.lam)
        if self.threshold == "soft":
            return soft_threshold(r, self.lam)
        raise ValueError("threshold must be 'hard' or 'soft'")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        n = X.shape[0]
        gamma = np.zeros(n)
        model = LinearRegression()

        for it in range(self.max_iter):
            gamma_old = gamma.copy()

            y_adjusted = y - gamma
            model.fit(X, y_adjusted)

            y_pred = model.predict(X)
            residual = y - y_pred
            gamma = self._threshold(residual)

            diff = np.linalg.norm(gamma - gamma_old) / (np.linalg.norm(gamma_old) + 1e-8)
            if diff < self.tol:
                break

        self.beta_ = model.coef_
        self.intercept_ = model.intercept_
        self.gamma_ = gamma
        self.n_iter_ = it + 1
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.beta_ + self.intercept_

    def detect_outliers(self):
        return np.flatnonzero(np.abs(self.gamma_) > 1e-8)


def _sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_logistic_offset(X, y, offset, max_iter=50, tol=1e-6):
    """
    Fit beta, intercept in P(y=1) = sigmoid(X @ beta + intercept + offset).
    IRLS with fixed per-sample offset (sparse gamma).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    offset = np.asarray(offset, dtype=float).ravel()

    n, p = X.shape
    X_aug = np.column_stack([X, np.ones(n)])
    theta = np.zeros(p + 1)

    for _ in range(max_iter):
        eta = X_aug @ theta + offset
        mu = _sigmoid(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-8)
        z = eta + (y - mu) / w

        sw = np.sqrt(w)
        Xw = X_aug * sw[:, None]
        zw = sw * (z - offset)

        theta_new, _, _, _ = np.linalg.lstsq(Xw, zw, rcond=None)
        if np.max(np.abs(theta_new - theta)) < tol:
            theta = theta_new
            break
        theta = theta_new

    eta = X_aug @ theta + offset
    mu = _sigmoid(eta)
    return theta[:-1], theta[-1], mu


class IPODLasso:
    """
    High-dimensional extension: y = X beta + gamma + epsilon,
    beta sparse (Lasso), gamma from IPOD thresholding.
    """

    def __init__(
        self,
        lam_gamma=2.5,
        lasso_alpha=0.08,
        threshold="hard",
        max_iter=100,
        tol=1e-6,
    ):
        self.lam_gamma = lam_gamma
        self.lasso_alpha = lasso_alpha
        self.threshold = threshold
        self.max_iter = max_iter
        self.tol = tol
        self.beta_ = None
        self.gamma_ = None
        self.intercept_ = 0.0
        self.n_iter_ = 0

    def _threshold(self, r):
        if self.threshold == "hard":
            return hard_threshold(r, self.lam_gamma)
        if self.threshold == "soft":
            return soft_threshold(r, self.lam_gamma)
        raise ValueError("threshold must be 'hard' or 'soft'")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n = X.shape[0]
        gamma = np.zeros(n)

        for it in range(self.max_iter):
            gamma_old = gamma.copy()
            y_adj = y - gamma
            model = Lasso(alpha=self.lasso_alpha, max_iter=8000, tol=1e-5)
            model.fit(X, y_adj)

            residual = y - model.predict(X)
            gamma = self._threshold(residual)

            diff = np.linalg.norm(gamma - gamma_old) / (np.linalg.norm(gamma_old) + 1e-8)
            if diff < self.tol:
                break

        self.beta_ = model.coef_
        self.intercept_ = model.intercept_
        self.gamma_ = gamma
        self.n_iter_ = it + 1
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.beta_ + self.intercept_

    def detect_outliers(self):
        return np.flatnonzero(np.abs(self.gamma_) > 1e-8)


class IPODLogistic:
    """
    Classification with label contamination.

    Model: P(y_i=1) = sigmoid(x_i^T beta + b + gamma_i).
    gamma_i sparse: sample-level logit shift (wrong label / outlier).
    """

    def __init__(
        self,
        lam_gamma=0.35,
        threshold="hard",
        max_iter=100,
        tol=1e-6,
    ):
        self.lam_gamma = lam_gamma
        self.threshold = threshold
        self.max_iter = max_iter
        self.tol = tol
        self.beta_ = None
        self.intercept_ = None
        self.gamma_ = None
        self.proba_ = None
        self.n_iter_ = 0

    def _threshold(self, r):
        if self.threshold == "hard":
            return hard_threshold(r, self.lam_gamma)
        if self.threshold == "soft":
            return soft_threshold(r, self.lam_gamma)
        raise ValueError("threshold must be 'hard' or 'soft'")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n = X.shape[0]
        gamma = np.zeros(n)

        for it in range(self.max_iter):
            gamma_old = gamma.copy()
            beta, intercept, mu = fit_logistic_offset(X, y, gamma)

            residual = y - mu
            gamma = self._threshold(residual)

            diff = np.linalg.norm(gamma - gamma_old) / (np.linalg.norm(gamma_old) + 1e-8)
            if diff < self.tol:
                break

        self.beta_ = beta
        self.intercept_ = intercept
        self.gamma_ = gamma
        self.proba_ = mu
        self.n_iter_ = it + 1
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        eta = X @ self.beta_ + self.intercept_
        return _sigmoid(eta)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def detect_contaminated(self):
        return np.flatnonzero(np.abs(self.gamma_) > 1e-8)
