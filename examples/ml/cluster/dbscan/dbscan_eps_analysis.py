from sklearn.datasets import make_blobs

from examples.ml.plot_utils import plot_dbscan_clusters
from library.ml.clusters.dbscan import DBSCAN
from library.ml.metrics.clustering import davies_bouldin_score, silhouette_score, calinski_harabasz_score


X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=1.2,
    random_state=42
)

eps_values = [0.2, 0.4, 0.6, 0.8]

results = []

for eps in eps_values:

    model = DBSCAN(
        eps=eps,
        min_samples=5
    )

    labels = model.fit_predict(X)

    print(f"\nDBSCAN with eps={eps}")
    print("------------------------")

    n_clusters = model.n_clusters_

    print("Clusters:", n_clusters)

    if n_clusters > 1:
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        ch = calinski_harabasz_score(X, labels)

        print("Silhouette:", sil)
        print("Davies-Bouldin:", db)
        print("Calinski-Harabasz:", ch)

        results.append((eps, sil, db, ch))

    plot_dbscan_clusters(
        X,
        labels,
        title=f"DBSCAN clustering (eps={eps})"
    )


print("\nSummary")
print("-------")

for r in results:
    print(
        f"eps={r[0]} | silhouette={r[1]:.3f} | DB={r[2]:.3f} | CH={r[3]:.3f}"
    )