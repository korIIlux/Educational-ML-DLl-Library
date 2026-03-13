import warnings
from typing import Optional

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.exceptions import InvalidParameterError
from library.ml.core.mixins import IterativeEstimatorMixin, ProbabilisticClassifierMixin
from library.ml.core.utils import check_X_y, check_is_fitted, check_array


class LogisticRegression(BaseEstimator, ProbabilisticClassifierMixin, IterativeEstimatorMixin):

    def __init__(
            self,
            lr: float = 0.01,
            max_iter: int = 1000,
            tol: float = 1e-6,
            alpha: float = 0.0,
            fit_intercept: bool = True,
            class_weight: Optional[dict] = None,
            random_state: Optional[int] = None,
    ):
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = check_X_y(X, y)

        classes = np.unique(y)
        if set(classes) - {0, 1}:
            raise InvalidParameterError("y", "Binary labels must be 0 and 1.")

        self.classes_ = classes

        if self.fit_intercept:
            X = self._add_intercept(X)

        rng = np.random.default_rng(self.random_state)

        n_samples, n_features = X.shape
        self.coef_ = rng.normal(size=n_features)

        self._initialize_history()

        sample_weights = self._compute_sample_weights(y)

        for _ in range(self.max_iter):

            logits = X @ self.coef_
            probs = self._sigmoid(logits)

            error = probs - y
            error *= sample_weights

            gradient = (1 / n_samples) * (X.T @ error) + self._l2_gradient()

            self.coef_ -= self.lr * gradient

            loss = self._binary_cross_entropy(y, probs, sample_weights) + self._l2_loss()
            self._update_history(loss)

            if np.linalg.norm(gradient) < self.tol:
                return self

        warnings.warn("Gradient descent did not converge", RuntimeWarning)
        return self

    def predict_proba(self, X: np.ndarray):
        check_is_fitted(self, "coef_")

        X = check_array(X)
        if self.fit_intercept:
            X = self._add_intercept(X)

        logits = X @ self.coef_
        probs = self._sigmoid(logits)

        return np.column_stack([1 - probs, probs])

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def _binary_cross_entropy(self, y, probs, sample_weights=None):
        eps = 1e-15
        probs = np.clip(probs, eps, 1 - eps)

        loss = -(y * np.log(probs) + (1 - y) * np.log(1 - probs))

        if sample_weights is not None:
            loss *= sample_weights

        return np.mean(loss)

    def _l2_gradient(self):
        if self.alpha == 0:
            return 0

        w = self.coef_.copy()
        if self.fit_intercept:
            w[0] = 0

        return 2 * self.alpha * w

    def _l2_loss(self):
        if self.alpha == 0:
            return 0

        w = self.coef_.copy()
        if self.fit_intercept:
            w[0] = 0

        return self.alpha * np.sum(w ** 2)

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(X)), X]

    def _compute_sample_weights(self, y):
        if self.class_weight is None:
            return np.ones_like(y, dtype=float)

        weights = np.ones_like(y, dtype=float)
        for cls, w in self.class_weight.items():
            weights[y == cls] = w

        return weights