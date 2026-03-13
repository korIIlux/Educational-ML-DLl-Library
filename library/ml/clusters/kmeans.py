from typing import Literal, Optional, List

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.mixins import IterativeEstimatorMixin
from library.ml.core.utils import check_array, check_is_fitted


class KMeans(BaseEstimator, IterativeEstimatorMixin):

    def __init__(
            self,
            n_clusters: int = 8,
            init: Literal["k-means++", "random"] = "k-means++",
            n_init: int = 10,
            max_iter: int = 300,
            tol: float = 1e-4,
            random_state: Optional[int] = None,
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self._initialize_history()

    def fit(self, X: np.ndarray):
        X = check_array(X)

        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf

        for _ in range(self.n_init):
            self._initialize_history()
            centroids = self._initialize_centroids(X, rng=rng)

            for _ in range(self.max_iter):
                labels = self._assign_clusters(X, centroids)
                new_centroids = self._update_centroids(X, labels, rng=rng)

                shift = np.linalg.norm(new_centroids - centroids)
                centroids = new_centroids

                inertia = self._compute_inertia(X, centroids, labels)
                self._update_history(inertia)

                if shift < self.tol:
                    break

            if inertia < best_inertia:
                best_inertia = inertia
                self.cluster_centers_ = centroids
                self.labels_ = labels
                self.inertia_ = inertia

        return self

    def predict(self, X: np.ndarray):
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X)
        return self._assign_clusters(X, self.cluster_centers_)

    def _initialize_centroids(self, X, rng):
        if self.init == "random":
            indices = np.random.choice(len(X), self.n_clusters, replace=False)
            return X[indices]

        if self.init == "k-means++":
            return self._kmeans_plus_plus(X, rng)

        raise ValueError("Init must be 'random' or 'k-means++'.")

    def _kmeans_plus_plus(self, X, rng):
        n_samples = X.shape[0]
        centroids = []

        idx = rng.integers(low=0, high=n_samples)
        centroids.append(X[idx])

        for _ in range(1, self.n_clusters):
            distances = self._euclidean_distance(X, np.array(centroids))
            closest_dist_sq = np.min(distances**2, axis=1)

            if closest_dist_sq.sum() == 0:
                probabilities = np.ones_like(closest_dist_sq) / len(closest_dist_sq)
            else:
                probabilities = closest_dist_sq / closest_dist_sq.sum()

            next_idx = np.random.choice(n_samples, p=probabilities)
            centroids.append(X[next_idx])

        return np.array(centroids)

    def _assign_clusters(self, X, centroids):
        distances = self._euclidean_distance(X, centroids)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels, rng):
        new_centroids = []

        for k in range(self.n_clusters):
            cluster_points = X[labels == k]

            if len(cluster_points) == 0:
                new_centroids.append(X[rng.integers(len(X))])
            else:
                new_centroids.append(cluster_points.mean(axis=0))

        return np.array(new_centroids)

    def _compute_inertia(self, X, centroids, labels):
        distances = self._euclidean_distance(X, centroids)
        closest = distances[np.arange(len(X)), labels]
        return np.sum(closest**2)

    def _euclidean_distance(self, X, Y):
        X_sq = np.sum(X**2, axis=1, keepdims=True)
        Y_sq = np.sum(Y**2, axis=1)

        cross = X @ Y.T
        dist_sq = X_sq + Y_sq - 2 * cross

        return np.sqrt(np.maximum(dist_sq, 0))

    @staticmethod
    def elbow_method(X: np.ndarray, k_range: List[int], **kmeans_kwargs):
        inertias = []

        for k in k_range:
            model = KMeans(n_clusters=k, **kmeans_kwargs)
            model.fit(X)
            inertias.append(model.inertia_)

        return inertias