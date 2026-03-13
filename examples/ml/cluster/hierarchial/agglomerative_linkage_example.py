from sklearn.datasets import make_moons

from examples.ml.plot_utils import plot_clusters_2d
from library.ml.clusters.hierarchical import AgglomerativeClustering
from library.ml.metrics.clustering import silhouette_score, davies_bouldin_score, calinski_harabasz_score

X, _ = make_moons(
    n_samples=400,
    noise=0.06,
    random_state=42
)

linkages = ["single", "complete", "average", "ward"]

for linkage in linkages:

    print(f"\nLinkage: {linkage}")
    print("--------------------")

    model = AgglomerativeClustering(
        n_clusters=2,
        linkage=linkage
    )

    labels = model.fit_predict(X)

    plot_clusters_2d(
        X,
        labels,
        title=f"Agglomerative Clustering ({linkage})"
    )

    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    ch = calinski_harabasz_score(X, labels)

    print("Silhouette:", sil)
    print("Davies-Bouldin:", db)
    print("Calinski-Harabasz:", ch)