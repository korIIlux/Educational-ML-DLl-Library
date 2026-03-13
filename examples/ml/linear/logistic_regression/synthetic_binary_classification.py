from sklearn.datasets import make_classification

from examples.ml.plot_utils import plot_decision_boundary, plot_loss_curve
from library.ml.linear_model.logistic_regression import LogisticRegression
from library.ml.metrics.classification import accuracy_score, precision_score, recall_score

X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    random_state=42
)

model = LogisticRegression(
    lr=0.1,
    max_iter=3000,
    alpha=0.01,
    random_state=42
)

model.fit(X, y)

preds = model.predict(X)

print("Accuracy:", accuracy_score(y, preds))
print("Precision:", precision_score(y, preds))
print("Recall:", recall_score(y, preds))


plot_decision_boundary(X, y, model, title="Logistic Regression Decision Boundary")
plot_loss_curve(model, title="Binary Cross Entropy Loss")