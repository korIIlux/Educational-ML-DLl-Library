from typing import Optional, Union

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.mixins import TransformerMixin
from library.ml.core.utils import check_array, check_is_fitted


class PCA(BaseEstimator, TransformerMixin):

    def __init__(
            self,
            n_components: Optional[Union[int, float]] = None,
            center: bool = True
    ):
        self.n_components = n_components
        self.center = center

    def fit(self, X, y=None):

        X = check_array(X)
        n_samples, n_features = X.shape

        if n_samples < 2:
            raise ValueError("PCA requires at least 2 samples.")

        if self.center:
            self.mean_ = np.mean(X, axis=0)
            X = X - self.mean_
        else:
            self.mean_ = np.zeros(n_features)

        U, S, Vt = np.linalg.svd(X, full_matrices=False)

        explained_variance = (S ** 2) / (n_samples - 1)
        total_variance = explained_variance.sum()

        explained_variance_ratio = explained_variance / total_variance  #сколько дисперсии объясняет каждая компонента

        n_selected = self._select_n_components(explained_variance_ratio)

        self.components_ = Vt[:n_selected]
        self.singular_values_ = S[:n_selected]

        self.explained_variance_ = explained_variance[:n_selected]
        self.explained_variance_ratio_ = explained_variance_ratio[:n_selected]

        self.n_components_ = n_selected
        self.n_features_in_ = n_features
        self.n_samples_ = n_samples

        return self

    def transform(self, X: np.ndarray):
        check_is_fitted(self, "components_")

        X = check_array(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Input feature dimension mismatch. ")

        X_centered = X - self.mean_
        return X_centered @ self.components_.T

    def inverse_transform(self, X_transformed: np.ndarray):
        check_is_fitted(self, "components_")
        return X_transformed @ self.components_ + self.mean_

    def _select_n_components(self, explained_variance_ratio):
        if self.n_components is None:
            return len(explained_variance_ratio)

        if isinstance(self.n_components, int):
            return min(self.n_components, len(explained_variance_ratio))

        if isinstance(self.n_components, float):
            if not (0 < self.n_components <= 1):
                raise ValueError("n_components as float must be in (0,1).")

            cumulative = np.cumsum(explained_variance_ratio)
            return np.searchsorted(cumulative, self.n_components) + 1

        raise ValueError("Invalid n_components type.")