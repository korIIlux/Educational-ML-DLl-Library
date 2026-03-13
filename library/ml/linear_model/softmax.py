import warnings
from typing import Optional

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.mixins import ProbabilisticClassifierMixin, IterativeEstimatorMixin
from library.ml.core.utils import check_X_y, check_is_fitted, check_array


class SoftmaxClassifier(BaseEstimator, ProbabilisticClassifierMixin, IterativeEstimatorMixin):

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

        self.classes_ = np.unique(y)
        y_encoded = self._encode_labels(y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        rng = np.random.default_rng(self.random_state)

        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        self.coef_ = rng.normal(scale=0.01, size=(n_features, n_classes))

        self._initialize_history()

        for _ in range(self.max_iter):

            logits = X @ self.coef_
            probs = self._softmax(logits)

            error = probs - y_encoded

            gradient = (1 / n_samples) * (X.T @ error) + self._l2_gradient()

            self.coef_ -= self.lr * gradient

            loss = self._cross_entropy(y_encoded, probs) + self._l2_loss()
            self._update_history(loss)

            if np.linalg.norm(gradient) < self.tol:
                return

        warnings.warn("SoftmaxClassifier did not converge")

    def predict_proba(self, X: np.ndarray):
        check_is_fitted(self, "coef_")

        X = check_array(X)
        if self.fit_intercept:
            X = self._add_intercept(X)

        logits = X @ self.coef_
        return self._softmax(logits)

    def _softmax(self, z):
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp = np.exp(z_shifted)
        return np.nan_to_num(exp / np.sum(exp, axis=1, keepdims=True))

    def _cross_entropy(self, y_true, probs):
        eps = 1e-15
        probs = np.clip(probs, eps, 1 - eps)
        return -np.mean(np.sum(y_true * np.log(probs), axis=1))

    def _l2_gradient(self):
        if self.alpha == 0:
            return 0

        w = self.coef_.copy()
        if self.fit_intercept:
            w[0, :] = 0

        return 2 * self.alpha * w

    def _l2_loss(self):
        if self.alpha == 0:
            return 0

        w = self.coef_.copy()
        if self.fit_intercept:
            w[0, :] = 0

        return self.alpha * np.sum(w ** 2)

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(X)), X]

    def _encode_labels(self, y):
        class_to_index = {c: i for i, c in enumerate(self.classes_)}
        y_indices = np.array([class_to_index[label] for label in y])

        one_hot = np.zeros((len(y), len(self.classes_)))
        one_hot[np.arange(len(y)), y_indices] = 1
        return one_hot