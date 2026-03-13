import numpy as np
from library.ml.core.utils import check_array, check_is_fitted


class StandardScaler:

    def __init__(self):
        pass

    def fit(self, X: np.ndarray):
        X = check_array(X)

        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)

        self.scale_[self.scale_ == 0] = 1.0

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X: np.ndarray):
        check_is_fitted(self, "mean_")

        X = check_array(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fit data")

        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray):
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray):
        check_is_fitted(self, "mean_")

        X = check_array(X)

        return X * self.scale_ + self.mean_