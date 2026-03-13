import numpy as np

from library.ml.core.utils import check_is_fitted
from library.ml.metrics.regression import r2_score, adjusted_r2_score


class RegressionMixin:

    def r2_score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)

        return r2_score(y, y_pred)

    def adjusted_r2_score(self, X: np.ndarray, y: np.ndarray) -> float:
        n_features = X.shape[1]
        y_pred = self.predict(X)

        return adjusted_r2_score(y, y_pred, n_features)


class IterativeEstimatorMixin:

    def _initialize_history(self):
        self.loss_history_ = []

    def _update_history(self, loss: float):
        self.loss_history_.append(loss)


class ProbabilisticClassifierMixin:

    def predict(self, X: np.ndarray):
        check_is_fitted(self, "classes_")
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)

        return self.classes_[idx]

    def predict_proba(self, X: np.ndarray):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement predict_proba."
        )


class TransformerMixin:

    def fit_transform(self, X: np.ndarray, y=None):
        return self.fit(X, y).transform(X)