"""Ridge regression in numpy (fast and stable on small samples)."""

import numpy as np


class Ridge:
    """Ridge on standardized features; the intercept is not penalized.

    Constant or near-constant columns (std <= 1e-12) receive zero weight instead of amplifying floating-point
    rounding noise, and missing feature entries are imputed with the fit-time column median so sparse exogenous
    columns do not wipe out training rows or emit NaN forecasts.
    """

    CONSTANT_EPS = 1e-12

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.mean = self.scale = self.coef = self.fill = self.active = None
        self.intercept = 0.0

    def _to_2d(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    def fit(self, X, y):
        X = self._to_2d(X)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        if len(y) < 2 or (self.alpha <= 0.0 and len(y) < X.shape[1] + 2):
            raise ValueError(f"only {len(y)} finite target rows for {X.shape[1]} features")
        cols = X.shape[1]
        self.fill = np.zeros(cols, dtype=float)
        X_clean = X.copy()
        for j in range(cols):
            finite = np.isfinite(X_clean[:, j])
            if np.any(finite):
                self.fill[j] = float(np.median(X_clean[finite, j]))
            X_clean[~finite, j] = self.fill[j]
        self.mean = X_clean.mean(axis=0)
        raw_scale = X_clean.std(axis=0)
        self.active = raw_scale > self.CONSTANT_EPS
        self.scale = np.where(self.active, raw_scale, 1.0)
        Z = np.where(self.active, (X_clean - self.mean) / self.scale, 0.0)
        self.intercept = float(y.mean())
        gram = Z.T @ Z + max(self.alpha, 1e-12) * np.eye(cols)
        self.coef = np.linalg.solve(gram, Z.T @ (y - self.intercept))
        self.coef = np.where(self.active, self.coef, 0.0)
        return self

    def predict(self, X):
        X = self._to_2d(X).copy()
        for j in range(X.shape[1]):
            bad = ~np.isfinite(X[:, j])
            if np.any(bad):
                X[bad, j] = self.fill[j]
        Z = np.where(self.active, (X - self.mean) / self.scale, 0.0)
        return self.intercept + Z @ self.coef
