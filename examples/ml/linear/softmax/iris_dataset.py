from sklearn.datasets import load_iris

from examples.ml.plot_utils import plot_loss_curve
from library.ml.core.utils import train_test_split
from library.ml.linear_model.softmax import SoftmaxClassifier
from library.ml.metrics.classification import accuracy_score, precision_score, recall_score, confusion_matrix
from library.ml.preprocessing.scaler import StandardScaler


X, y = load_iris(return_X_y=True)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SoftmaxClassifier(
    lr=0.05,
    max_iter=5000,
    alpha=0.01,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision (macro):", precision_score(y_test, y_pred))
print("Recall (macro):", recall_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

plot_loss_curve(model, title="Softmax Cross-Entropy Loss on Iris")