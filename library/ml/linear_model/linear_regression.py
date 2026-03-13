import warnings
from typing import Literal, Optional

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.exceptions import InvalidParameterError
from library.ml.core.mixins import RegressionMixin, IterativeEstimatorMixin
from library.ml.core.utils import check_X_y, check_is_fitted, check_array


class LinearRegression(BaseEstimator, RegressionMixin, IterativeEstimatorMixin):

    def __init__(
            self,
            method: Literal["gd", "normal", "pinv"] = "gd",
            penalty: Literal["none", "l1", "l2", "elasticnet"] = "none",
            alpha: float = 0.0,
            l1_ratio: float = 0.5,
            lr: float = 0.01,
            max_iter: int = 1000,
            tol: float = 1e-6,
            fit_intercept: bool = True,
            random_state: Optional[int] = None,
    ):
        self.method = method
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = check_X_y(X, y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        if self.method == "gd":
            self._fit_gd(X, y)

        elif self.method == "normal":
            if self.penalty == "l2":
                self._fit_ridge_closed_form(X, y)
            else:
                self._fit_normal(X, y)

        elif self.method == "pinv":
            self._fit_pinv(X, y)

        else:
            raise InvalidParameterError("method")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "coef_")

        X = check_array(X)
        if self.fit_intercept:
            X = self._add_intercept(X)

        return X @ self.coef_

    def _fit_gd(self, X: np.ndarray, y: np.ndarray):
        if self.lr <= 0:
            raise InvalidParameterError("lr", "Learning rate must be positive")

        rng = np.random.default_rng(self.random_state)

        n_samples, n_features = X.shape
        self.coef_ = rng.normal(size=n_features)

        self._initialize_history()

        for i in range(self.max_iter):
            y_pred = X @ self.coef_
            error = y_pred - y

            gradient = (2 / n_samples) * (X.T @ error)
            gradient += self._regularization_gradient()

            self.coef_ -= self.lr * gradient

            loss = np.mean(error ** 2) + self._regularization_loss()
            self._update_history(loss)

            if np.linalg.norm(gradient) < self.tol:
                return

        warnings.warn("Gradient descent did not converge", RuntimeWarning)

    def _fit_normal(self, X: np.ndarray, y: np.ndarray):
        XtX = X.T @ X
        Xty = X.T @ y

        try:
            self.coef_ = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.pinv(X) @ y

    def _fit_ridge_closed_form(self, X: np.ndarray, y: np.ndarray):
        n_features = X.shape[1]
        I = np.eye(n_features)

        if self.fit_intercept:
            I[0, 0] = 0

        XtX = X.T @ X
        Xty = X.T @ y

        try:
            self.coef_ = np.linalg.solve(XtX + self.alpha * I, Xty)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.pinv(XtX + self.alpha * I) @ Xty

    def _fit_pinv(self, X: np.ndarray, y: np.ndarray):
        self.coef_ = np.linalg.pinv(X) @ y

    def _regularization_gradient(self):
        if self.penalty == "none" or self.alpha == 0:
            return 0

        w = self.coef_

        if self.fit_intercept:
            w = w.copy()
            w[0] = 0

        if self.penalty == "l2":
            return 2 * self.alpha * w

        if self.penalty == "l1":
            return self.alpha * np.sign(w)

        if self.penalty == "elasticnet":
            l1 = self.l1_ratio * np.sign(w)
            l2 = (1 - self.l1_ratio) * 2 * w
            return self.alpha * (l1 + l2)

        raise InvalidParameterError("penalty")

    def _regularization_loss(self):
        if self.penalty == "none" or self.alpha == 0:
            return 0

        w = self.coef_

        if self.fit_intercept:
            w = w.copy()
            w[0] = 0

        if self.penalty == "l2":
            return self.alpha * np.sum(w ** 2)

        if self.penalty == "l1":
            return self.alpha * np.sum(np.abs(w))

        if self.penalty == "elasticnet":
            l1 = self.l1_ratio * np.sum(np.abs(w))
            l2 = (1 - self.l1_ratio) * np.sum(w ** 2)
            return self.alpha * (l1 + l2)

        raise InvalidParameterError("penalty")

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(X)), X]