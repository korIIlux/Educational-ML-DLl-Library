from typing import Literal

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.exceptions import InvalidParameterError
from library.ml.core.utils import check_array


class DBSCAN(BaseEstimator):

    def __init__(
            self,
            eps: float = 0.5,
            min_samples: int = 5,
            metric: Literal["euclidean", "manhattan"] = "euclidean",
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric

    def fit(self, X: np.ndarray):
        X = check_array(X)

        if X.shape[0] == 0:
            raise ValueError("Empty dataset")

        if self.eps <= 0:
            raise InvalidParameterError("eps", "Must be greater than 0")

        if self.min_samples < 2:
            raise InvalidParameterError("min_samples", "Must be greater than 2")

        if self.metric not in ("euclidean", "manhattan"):
            raise InvalidParameterError("metric", "Unsupported metric")

        self.X_ = X
        n_samples = X.shape[0]

        distances = self._compute_distances(X)
        neighbor_matrix = distances <= self.eps

        labels = np.full(n_samples, -2)
        visited = np.zeros(n_samples, dtype=bool)

        cluster_id = 0

        for i in range(n_samples):

            if visited[i]:
                continue

            neighbor_idxs = np.where(neighbor_matrix[i])[0]

            if len(neighbor_idxs) < self.min_samples:
                visited[i] = True
                if labels[i] == -2:
                    labels[i] = -1
            else:
                visited[i] = True
                self._expand_cluster(
                    i, neighbor_idxs, cluster_id, labels, visited, neighbor_matrix
                )
                cluster_id += 1

        self.labels_ = labels
        self.n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)

        return self

    def fit_predict(self, X: np.ndarray):
        self.fit(X)
        return self.labels_

    def _expand_cluster(
            self,
            point_idx,
            neighbor_idxs,
            cluster_id,
            labels,
            visited,
            neighbors
    ):

        labels[point_idx] = cluster_id

        queue = list(neighbor_idxs)
        i = 0

        while i < len(queue):

            neighbor = queue[i]

            if not visited[neighbor]:

                visited[neighbor] = True
                neighbor_neighbors = np.where(neighbors[neighbor])[0]

                if len(neighbor_neighbors) >= self.min_samples:
                    for n in neighbor_neighbors:
                        if n not in queue:
                            queue.append(n)

            if labels[neighbor] in (-2, -1):
                labels[neighbor] = cluster_id

            i += 1

    def _compute_distances(self, X):

        if self.metric == "euclidean":
            return self._euclidean_distance(X)

        if self.metric == "manhattan":
            return self._manhattan_distance(X)

        raise InvalidParameterError("metric", "Unsupported metric")

    def _euclidean_distance(self, X):
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)
        cross = X @ X.T
        dist_sq = X_sq + X_sq.T - 2 * cross

        return np.sqrt(np.maximum(dist_sq, 0))

    def _manhattan_distance(self, X):
        return np.sum(
            np.abs(X[:, None, :] - X[None, :, :]),
            axis=2
        )