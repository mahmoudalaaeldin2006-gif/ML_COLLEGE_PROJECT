"""Reusable NumPy linear regression estimator.

X must contain numeric features; y must contain numeric target values.
degree=1 gives a straight-line/hyperplane model. degree>1 adds polynomial
powers and interactions, allowing curved relationships.
This module contains only reusable model and metric components: no demo,
dataset loading, splitting, or plotting.
"""
from itertools import combinations_with_replacement
import numpy as np


class LinearRegression:
    def __init__(self, fit_intercept=True, degree=1):
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.fit_intercept = bool(fit_intercept)
        self.degree = degree
        self.is_fitted_ = False

    @staticmethod
    def _validate_X(X):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must contain numeric features") from exc
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
            raise ValueError("X must be a non-empty 1D or 2D array")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinity; preprocess it first")
        return X

    @staticmethod
    def _validate_y(y, n_samples):
        try:
            y = np.asarray(y, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must contain numeric target values") from exc
        if y.ndim not in (1, 2) or (y.ndim == 2 and y.shape[1] == 0):
            raise ValueError("y must have shape (n_samples,) or (n_samples, n_targets)")
        if y.shape[0] != n_samples:
            raise ValueError("X and y must contain the same number of samples")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinity; preprocess it first")
        return y

    def _expand_features(self, X):
        columns = [X[:, j] for j in range(X.shape[1])]
        for degree in range(2, self.degree + 1):
            for indices in combinations_with_replacement(range(X.shape[1]), degree):
                term = np.ones(X.shape[0])
                for j in indices:
                    term *= X[:, j]
                columns.append(term)
        return np.column_stack(columns)

    def fit(self, X, y):
        X = self._validate_X(X)
        y = self._validate_y(y, X.shape[0])
        Z = self._expand_features(X)

        self.n_features_in_ = X.shape[1]
        self.n_features_out_ = Z.shape[1]
        self.n_samples_seen_ = X.shape[0]
        self.n_outputs_ = 1 if y.ndim == 1 else y.shape[1]

        if self.fit_intercept:
            A = np.column_stack((np.ones(X.shape[0]), Z))
        else:
            A = Z

        # Least-squares solution using SVD-based NumPy solver.
        params, _, self.rank_, self.singular_ = np.linalg.lstsq(A, y, rcond=None)

        if self.fit_intercept:
            intercept = params[0]
            coefficients = params[1:]
        else:
            intercept = 0.0
            coefficients = params

        if y.ndim == 1:
            self.intercept_ = float(intercept)
            self.coef_ = np.asarray(coefficients).reshape(-1)
        else:
            self.intercept_ = np.asarray(intercept).reshape(-1)
            self.coef_ = np.asarray(coefficients).T

        self.is_fitted_ = True
        return self

    def predict(self, X):
        self._check_is_fitted()
        X = self._validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        Z = self._expand_features(X)
        if self.n_outputs_ == 1:
            return Z @ self.coef_ + self.intercept_
        return Z @ self.coef_.T + self.intercept_

    def score(self, X, y):
        X = self._validate_X(X)
        y = self._validate_y(y, X.shape[0])
        pred = self.predict(X)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
            pred = pred.reshape(-1, 1)
        residual = np.sum((y - pred) ** 2, axis=0)
        total = np.sum((y - np.mean(y, axis=0)) ** 2, axis=0)
        scores = np.ones_like(total, dtype=float)
        nonconstant = total != 0
        scores[nonconstant] = 1 - residual[nonconstant] / total[nonconstant]
        scores[~nonconstant & (residual != 0)] = 0.0
        return float(np.mean(scores))

    def get_params(self):
        return {"fit_intercept": self.fit_intercept, "degree": self.degree}

    def set_params(self, **params):
        unknown = set(params) - {"fit_intercept", "degree"}
        if unknown:
            raise ValueError(f"Unknown parameter(s): {sorted(unknown)}")
        degree = params.get("degree", self.degree)
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1:
            raise ValueError("degree must be a positive integer")
        self.degree = degree
        self.fit_intercept = bool(params.get("fit_intercept", self.fit_intercept))
        self.is_fitted_ = False
        return self

    def _check_is_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("Call fit(X, y) before predict() or score().")


def mean_absolute_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Inputs must have equal, non-empty shapes")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Inputs must be finite")
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Inputs must have equal, non-empty shapes")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Inputs must be finite")
    return float(np.mean((y_true - y_pred) ** 2))
