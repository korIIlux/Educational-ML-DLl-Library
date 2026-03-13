from sklearn.datasets import load_digits

from examples.ml.plot_utils import plot_pca_2d, plot_explained_variance_ratio
from library.ml.decomposition.pca import PCA


X, y = load_digits(return_X_y=True)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plot_pca_2d(X_pca, y, title="PCA Projection of Digits Dataset to 2D")
plot_explained_variance_ratio(pca, title="Explained Variance Ratio (Digits Dataset)")