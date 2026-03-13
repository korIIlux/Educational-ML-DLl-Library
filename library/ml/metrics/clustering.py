import numpy as np

from library.ml.core.utils import pairwise_euclidean_distance


def silhouette_score(X, labels):

    mask = labels != -1
    X = X[mask]
    labels = labels[mask]

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2:
        return 0.0

    n = len(X)

    distances = pairwise_euclidean_distance(X)

    sil_samples = []

    for i in range(n):

        same_cluster = labels == labels[i]

        if np.sum(same_cluster) <= 1:
            sil_samples.append(0)
            continue

        same_cluster[i] = False

        a = np.mean(distances[i, same_cluster])

        b = np.inf

        for label in unique_labels:
            if label == labels[i]:
                continue

            cluster_mask = labels == label
            b = min(b, np.mean(distances[i, cluster_mask]))

        sil_samples.append((b - a) / max(a, b))

    return float(np.mean(sil_samples))


def davies_bouldin_score(X, labels):

    mask = labels != -1
    X = X[mask]
    labels = labels[mask]

    unique_labels = np.unique(labels)

    k = len(unique_labels)

    if k < 2:
        return 0.0

    centroids = np.array([
        X[labels == label].mean(axis=0)
        for label in unique_labels
    ])

    cluster_scatter = np.array([
        np.mean(np.linalg.norm(X[labels == label] - centroids[i], axis=1))
        for i, label in enumerate(unique_labels)
    ])

    db_index = []

    for i in range(k):

        ratios = []

        for j in range(k):

            if i == j:
                continue

            numerator = cluster_scatter[i] + cluster_scatter[j]

            denominator = np.linalg.norm(centroids[i] - centroids[j]) + 1e-15

            ratios.append(numerator / denominator)

        db_index.append(max(ratios))

    return float(np.mean(db_index))


def calinski_harabasz_score(X, labels):

    mask = labels != -1
    X = X[mask]
    labels = labels[mask]

    unique_labels = np.unique(labels)

    k = len(unique_labels)
    n = len(X)

    if k < 2:
        return 0.0

    overall_mean = np.mean(X, axis=0)

    between = 0.0
    within = 0.0

    for label in unique_labels:

        cluster = X[labels == label]

        n_k = len(cluster)

        if n_k == 0:
            continue

        mean_k = np.mean(cluster, axis=0)

        between += n_k * np.sum((mean_k - overall_mean) ** 2)

        within += np.sum((cluster - mean_k) ** 2)

    return (between / (k - 1)) / (within / (n - k) + 1e-15)