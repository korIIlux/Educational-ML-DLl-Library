from sklearn.datasets import load_breast_cancer

from examples.ml.plot_utils import plot_loss_curve
from library.ml.core.utils import train_test_split
from library.ml.linear_model.logistic_regression import LogisticRegression
from library.ml.metrics.classification import confusion_matrix, recall_score, precision_score, accuracy_score
from library.ml.preprocessing.scaler import StandardScaler


X, y = load_breast_cancer(return_X_y=True)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(
    lr=0.01,
    max_iter=5000,
    alpha=0.01,
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

plot_loss_curve(model, title="Breast Cancer Logistic Loss")