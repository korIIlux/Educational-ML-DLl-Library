from sklearn.datasets import make_classification

from examples.ml.plot_utils import plot_decision_boundary, plot_loss_curve
from library.ml.linear_model.softmax import SoftmaxClassifier
from library.ml.metrics.classification import accuracy_score

X, y = make_classification(
    n_samples=500,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_classes=3,
    n_clusters_per_class=1,
    random_state=42
)

model = SoftmaxClassifier(
    lr=0.1,
    max_iter=3000,
    alpha=0.01,
    random_state=42
)

model.fit(X, y)

preds = model.predict(X)

print("Accuracy:", accuracy_score(y, preds))

# plots
plot_decision_boundary(X, y, model, title="Softmax Decision Boundary (3 classes)")
plot_loss_curve(model, title="Softmax Cross-Entropy Loss")