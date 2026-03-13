from sklearn.datasets import make_blobs

from examples.ml.plot_utils import plot_clusters_2d
from library.ml.clusters.hierarchical import AgglomerativeClustering
from library.ml.metrics.clustering import silhouette_score, davies_bouldin_score, calinski_harabasz_score


X, _ = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=0.7,
    random_state=42
)


cluster_range = [2, 3, 4, 5, 6]

results = []


for k in cluster_range:

    print(f"\nClusters: {k}")
    print("--------------------")

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X)

    plot_clusters_2d(
        X,
        labels,
        title=f"Agglomerative Clustering (k={k})"
    )

    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    ch = calinski_harabasz_score(X, labels)

    results.append((k, sil, db, ch))

    print("Silhouette:", sil)
    print("Davies-Bouldin:", db)
    print("Calinski-Harabasz:", ch)


print("\nSummary")
print("--------")

for r in results:
    print(
        f"k={r[0]} | "
        f"silhouette={r[1]:.3f} | "
        f"davies-bouldin={r[2]:.3f} | "
        f"calinski-harabasz={r[3]:.3f}"
    )