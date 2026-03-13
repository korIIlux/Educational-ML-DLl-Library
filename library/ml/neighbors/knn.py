from typing import Literal

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.exceptions import InvalidParameterError
from library.ml.core.utils import check_array, check_is_fitted, check_X_y


class KNN(BaseEstimator):

    def __init__(
            self,
            n_neighbors: int = 5,
            task: Literal["classification", "regression"] = "classification",
            weights: Literal["uniform", "distance"] = "uniform",
            metric: Literal["euclidean", "manhattan", "cosine"] = "euclidean"
    ):
        self.n_neighbors = n_neighbors
        self.task = task
        self.weights = weights
        self.metric = metric

    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = check_X_y(X, y)

        self.X_train_ = X
        self.y_train_ = y

        if self.task not in ("classification", "regression"):
            raise InvalidParameterError("task", "Must be 'classification' or 'regression'")

        if self.weights not in ("uniform", "distance"):
            raise InvalidParameterError("weights", "Must be 'uniform' or 'distance'")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
         check_is_fitted(self, "X_train_")

         X = check_array(X)

         distances = self._compute_distances(X)
         neighbors_idx = self._get_k_neighbors(distances)

         neighbors_y = self.y_train_[neighbors_idx]

         if self.task == "classification":
             return self._predict_classification(neighbors_y, distances, neighbors_idx)

         return self._predict_regression(neighbors_y, distances, neighbors_idx)

    def _compute_distances(self, X):

        if self.metric == "euclidean":
            return self._euclidean_distance(X)

        if self.metric == "manhattan":
            return self._manhattan_distance(X)

        if self.metric == "cosine":
            return self._cosine_distance(X)

        raise InvalidParameterError("metric", "Unsupported metric")

    def _euclidean_distance(self, X):
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)
        train_sq = np.sum(self.X_train_ ** 2, axis=1)

        cross = X @ self.X_train_.T
        dist_sq = X_sq + train_sq - 2 * cross

        return np.sqrt(np.maximum(dist_sq, 0))

    def _manhattan_distance(self, X):
        return np.sum(
            np.abs(X[:, None, :] - self.X_train_[None, :, :]),
            axis=2
        )

    def _cosine_distance(self, X):
        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-15)
        train_norm = self.X_train_ / (
                np.linalg.norm(self.X_train_, axis=1, keepdims=True) + 1e-15
        )

        similarity = X_norm @ train_norm.T
        return 1 - similarity

    def _get_k_neighbors(self, distances):
        k = self.n_neighbors

        idx_unsorted = np.argpartition(distances, k, axis=1)[:, :k]
        sorted_idx = np.argsort(distances[np.arange(distances.shape[0])[:, None], idx_unsorted], axis=1)
        return idx_unsorted[np.arange(distances.shape[0])[:, None], sorted_idx]

    def _predict_classification(self, neighbors_y, distances, neighbors_idx):

        if self.weights == "uniform":
            return self._majority_vote(neighbors_y)

        weights = 1 / np.maximum(distances[np.arange(distances.shape[0])[:, None], neighbors_idx], 1e-15)
        return self._weighted_vote(neighbors_y, weights)

    def _predict_regression(self, neighbors_y, distances, neighbors_idx):

        if self.weights == "uniform":
            return np.mean(neighbors_y, axis=1)

        weights = 1 / np.maximum(distances[np.arange(distances.shape[0])[:, None], neighbors_idx], 1e-15)
        return np.sum(weights * neighbors_y, axis=1) / np.sum(weights, axis=1)

    def _majority_vote(self, neighbors_y):
        from collections import Counter
        return np.array([
            Counter(row).most_common(1)[0][0]
            for row in neighbors_y
        ])

    def _weighted_vote(self, neighbors_y, weights):
        predictions = []

        for labels, w in zip(neighbors_y, weights):
            score = {}
            for label, weight in zip(labels, w):
                score[label] = score.get(label, 0) + weight
            predictions.append(max(score, key=score.get))

        return np.array(predictions)