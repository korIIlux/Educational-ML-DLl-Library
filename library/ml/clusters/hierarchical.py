import heapq
from typing import Literal

import numpy as np

from library.ml.core.base import BaseEstimator
from library.ml.core.exceptions import InvalidParameterError
from library.ml.core.utils import check_array

LinkageType = Literal["single", "complete", "average", "ward"]


class AgglomerativeClustering(BaseEstimator):

    def __init__(
        self,
        n_clusters: int = 2,
        linkage: LinkageType = "ward",
        metric: str = "euclidean",
    ):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = metric

    def fit(self, X: np.ndarray):

        X = check_array(X)

        n_samples = X.shape[0]

        if n_samples == 0:
            raise ValueError("Empty dataset")

        if self.n_clusters < 1:
            raise InvalidParameterError("n_clusters", "Must be >=1")

        if self.n_clusters > n_samples:
            raise InvalidParameterError(
                "n_clusters",
                "Cannot exceed number of samples"
            )

        if self.linkage not in ["single", "complete", "average", "ward"]:
            raise InvalidParameterError("linkage", "Unsupported linkage")

        if self.linkage == "ward" and self.metric != "euclidean":
            raise InvalidParameterError(
                "metric",
                "Ward requires euclidean metric"
            )

        if self.metric != "euclidean":
            raise InvalidParameterError("metric", "Unsupported metric")

        self.X_ = X

        # --- INITIAL CLUSTERS ---
        clusters = {i: [i] for i in range(n_samples)}

        centroids = {i: X[i] for i in range(n_samples)}
        sizes = {i: 1 for i in range(n_samples)}

        active = set(range(n_samples))

        # --- INITIAL DISTANCES ---
        heap = []

        for i in range(n_samples):
            for j in range(i + 1, n_samples):

                dist = self._cluster_distance(
                    i, j,
                    clusters,
                    centroids,
                    sizes
                )

                heapq.heappush(heap, (dist, i, j))

        next_cluster_id = n_samples

        while len(active) > self.n_clusters:

            dist, i, j = heapq.heappop(heap)

            if i not in active or j not in active:
                continue

            new_cluster = clusters[i] + clusters[j]

            clusters[next_cluster_id] = new_cluster
            sizes[next_cluster_id] = sizes[i] + sizes[j]

            centroids[next_cluster_id] = (
                sizes[i] * centroids[i] + sizes[j] * centroids[j]
            ) / sizes[next_cluster_id]

            active.remove(i)
            active.remove(j)
            active.add(next_cluster_id)

            for k in active:

                if k == next_cluster_id:
                    continue

                dist = self._cluster_distance(
                    next_cluster_id,
                    k,
                    clusters,
                    centroids,
                    sizes
                )

                heapq.heappush(heap, (dist, next_cluster_id, k))

            next_cluster_id += 1

        final_clusters = [clusters[c] for c in active]

        labels = np.zeros(n_samples, dtype=int)

        for cluster_id, cluster in enumerate(final_clusters):
            for idx in cluster:
                labels[idx] = cluster_id

        self.labels_ = labels
        self.n_clusters_ = len(final_clusters)

        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_


    def _cluster_distance(self, c1, c2, clusters, centroids, sizes):

        if self.linkage == "ward":
            return self._ward_distance(c1, c2, centroids, sizes)

        idx1 = clusters[c1]
        idx2 = clusters[c2]

        points1 = self.X_[idx1]
        points2 = self.X_[idx2]

        dists = np.linalg.norm(
            points1[:, None] - points2[None, :],
            axis=2
        )

        if self.linkage == "single":
            return np.min(dists)

        if self.linkage == "complete":
            return np.max(dists)

        if self.linkage == "average":
            return np.mean(dists)

        raise InvalidParameterError("linkage", "Unsupported linkage")

    def _ward_distance(self, c1, c2, centroids, sizes):

        n1 = sizes[c1]
        n2 = sizes[c2]

        mean1 = centroids[c1]
        mean2 = centroids[c2]

        return (n1 * n2) / (n1 + n2) * np.sum((mean1 - mean2) ** 2)