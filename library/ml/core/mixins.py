import numpy as np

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