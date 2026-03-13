from sklearn.datasets import make_regression

from examples.ml.plot_utils import plot_knn_regression
from library.ml.neighbors.knn import KNN

X, y = make_regression(
    n_samples=200,
    n_features=1,
    noise=15,
    random_state=42
)


model = KNN(n_neighbors=5, task="regression", weights="distance")
model.fit(X, y)

plot_knn_regression(X, y, model, title="KNN Regression Prediction vs True")