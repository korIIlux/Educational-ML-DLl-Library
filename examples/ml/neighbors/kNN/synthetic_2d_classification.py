from sklearn.datasets import make_classification

from examples.ml.plot_utils import plot_decision_boundary
from library.ml.metrics.classification import accuracy_score, precision_score, recall_score
from library.ml.neighbors.knn import KNN

X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_classes=2,
    random_state=42
)

model = KNN(n_neighbors=5, task="classification", weights="distance")
model.fit(X, y)

y_pred = model.predict(X)
print("Accuracy:", accuracy_score(y, y_pred))
print("Precision:", precision_score(y, y_pred))
print("Recall:", recall_score(y, y_pred))

plot_decision_boundary(X, y, model, title="KNN Classification Decision Boundary")