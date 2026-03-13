from sklearn.datasets import make_moons, make_circles

from examples.ml.plot_utils import plot_dbscan_clusters
from library.ml.clusters.dbscan import DBSCAN
from library.ml.metrics.clustering import silhouette_score, davies_bouldin_score, calinski_harabasz_score


X_moons, _ = make_moons(
    n_samples=400,
    noise=0.05,
    random_state=0
)

model_moons = DBSCAN(
    eps=0.3,
    min_samples=5,
    metric="euclidean"
)

labels_moons = model_moons.fit_predict(X_moons)

plot_dbscan_clusters(
    X_moons,
    labels_moons,
    title="DBSCAN — Moons dataset"
)

print("\nMoons dataset metrics")
print("---------------------")
print("Clusters:", model_moons.n_clusters_)
print("Silhouette:", silhouette_score(X_moons, labels_moons))
print("Davies-Bouldin:", davies_bouldin_score(X_moons, labels_moons))
print("Calinski-Harabasz:", calinski_harabasz_score(X_moons, labels_moons))



X_circles, _ = make_circles(
    n_samples=400,
    noise=0.05,
    factor=0.5,
    random_state=42
)

model_circles = DBSCAN(
    eps=0.15,
    min_samples=5
)

labels_circles = model_circles.fit_predict(X_circles)

plot_dbscan_clusters(
    X_circles,
    labels_circles,
    title="DBSCAN — Circles dataset"
)

print("\nCircles dataset metrics")
print("-----------------------")
print("Clusters:", model_circles.n_clusters_)
print("Silhouette:", silhouette_score(X_circles, labels_circles))
print("Davies-Bouldin:", davies_bouldin_score(X_circles, labels_circles))
print("Calinski-Harabasz:", calinski_harabasz_score(X_circles, labels_circles))