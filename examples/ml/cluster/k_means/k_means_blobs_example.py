from sklearn.datasets import make_blobs

from examples.ml.plot_utils import plot_clusters_2d, plot_elbow
from library.ml.clusters.kmeans import KMeans
from library.ml.metrics.clustering import silhouette_score, davies_bouldin_score, calinski_harabasz_score

X, y_true = make_blobs(
    n_samples=300, centers=4, cluster_std=0.6, random_state=42
)

kmeans_pp = KMeans(n_clusters=4, init='k-means++', n_init=5, max_iter=100, random_state=42)
kmeans_pp.fit(X)

plot_clusters_2d(X, kmeans_pp.labels_, centroids=kmeans_pp.cluster_centers_, title="KMeans++ Clusters")

print("KMeans++ metrics:")
print("Silhouette:", silhouette_score(X, kmeans_pp.labels_))
print("Davies-Bouldin:", davies_bouldin_score(X, kmeans_pp.labels_))
print("Calinski-Harabasz:", calinski_harabasz_score(X, kmeans_pp.labels_))

kmeans_rand = KMeans(n_clusters=4, init='random', n_init=5, max_iter=100, random_state=42)
kmeans_rand.fit(X)

plot_clusters_2d(X, kmeans_rand.labels_, centroids=kmeans_rand.cluster_centers_, title="Random Init Clusters")


k_range = range(1, 10)
inertias_pp = KMeans.elbow_method(X, k_range, init='k-means++', n_init=5, max_iter=100, random_state=42)
inertias_rand = KMeans.elbow_method(X, k_range, init='random', n_init=5, max_iter=100, random_state=42)

plot_elbow(k_range, inertias_pp, title="Elbow Method - k-means++")
plot_elbow(k_range, inertias_rand, title="Elbow Method - random")