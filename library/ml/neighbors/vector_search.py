from typing import Optional, Tuple

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.utils import check_array, check_is_fitted


class CosineSearch(BaseEstimator):

    def __init__(self, normalize: bool = True):
        self.normalize = normalize

    def fit(self, X: np.ndarray, ids: Optional[np.ndarray] = None):

        X = check_array(X)

        if self.normalize:
            X = self._normalize(X)

        self.vectors_ = X
        self.ids_ = ids if ids is not None else np.arange(len(X))

        return self

    def search(self, queries: np.ndarray, k: int = 5, return_scores: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        check_is_fitted(self, "vectors_")

        queries = check_array(queries)

        if self.normalize:
            queries = self._normalize(queries)

        scores = queries @ self.vectors_.T

        idx = np.argpartition(-scores, k, axis=1)[:, :k]

        sorted_idx = np.take_along_axis(
            idx,
            np.argsort(-np.take_along_axis(scores, idx, axis=1)),
            axis=1
        )

        top_ids = self.ids_[sorted_idx]

        if return_scores:
            top_scores = np.take_along_axis(scores, sorted_idx, axis=1)
            return top_ids, top_scores

        return top_ids

    def _normalize(self, X):
        norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-15
        return X / norm