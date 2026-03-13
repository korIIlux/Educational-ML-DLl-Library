from sklearn.datasets import make_moons, make_circles

from examples.ml.plot_utils import plot_clusters_2d
from library.ml.clusters.kmeans import KMeans
from library.ml.metrics.clustering import silhouette_score, davies_bouldin_score, calinski_harabasz_score

X_moons, y_moons = make_moons(
    n_samples=300, noise=0.1, random_state=42
)

kmeans_moons = KMeans(
    n_clusters=2, init='k-means++', n_init=5, max_iter=100, random_state=42
)
kmeans_moons.fit(X_moons)


plot_clusters_2d(X_moons, kmeans_moons.labels_, centroids=kmeans_moons.cluster_centers_, title="Moons Clusters")
print("Moons metrics:")
print("Silhouette:", silhouette_score(X_moons, kmeans_moons.labels_))
print("Davies-Bouldin:", davies_bouldin_score(X_moons, kmeans_moons.labels_))
print("Calinski-Harabasz:", calinski_harabasz_score(X_moons, kmeans_moons.labels_))


X_circles, y_circles = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=42)
kmeans_circles = KMeans(n_clusters=2, init='random', n_init=5, max_iter=100, random_state=42)
kmeans_circles.fit(X_circles)

plot_clusters_2d(X_circles, kmeans_circles.labels_, centroids=kmeans_circles.cluster_centers_, title="Circles Clusters")
print("Circles metrics:")
print("Silhouette:", silhouette_score(X_circles, kmeans_circles.labels_))
print("Davies-Bouldin:", davies_bouldin_score(X_circles, kmeans_circles.labels_))
print("Calinski-Harabasz:", calinski_harabasz_score(X_circles, kmeans_circles.labels_))


kmeans_moons3 = KMeans(n_clusters=3, init='k-means++', n_init=5, max_iter=100, random_state=42)
kmeans_moons3.fit(X_moons)

plot_clusters_2d(X_moons, kmeans_moons3.labels_, centroids=kmeans_moons3.cluster_centers_, title="Moons with 3 Clusters")
