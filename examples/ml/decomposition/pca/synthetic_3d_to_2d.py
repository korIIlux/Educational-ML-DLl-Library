from sklearn.datasets import make_classification

from examples.ml.plot_utils import plot_pca_2d, plot_explained_variance_ratio
from library.ml.decomposition.pca import PCA

X, y = make_classification(
    n_samples=300,
    n_features=3,
    n_informative=3,
    n_redundant=0,
    n_classes=3,
    n_clusters_per_class=1,
    random_state=42
)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plot_pca_2d(X_pca, y, title="PCA Projection of Synthetic 3D Data to 2D")
plot_explained_variance_ratio(pca, title="Explained Variance Ratio (Synthetic 3D)")