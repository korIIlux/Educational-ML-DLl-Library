from sklearn.datasets import fetch_california_housing

from examples.ml.plot_utils import plot_loss_curve
from library.ml.core.utils import train_test_split
from library.ml.linear_model.linear_regression import LinearRegression
from library.ml.preprocessing.scaler import StandardScaler


X, y = fetch_california_housing(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression(
    method="gd",
    penalty="l2",
    alpha=0.01,
    lr=0.01,
    max_iter=3000,
    tol=1e-6,
    random_state=42
)

model.fit(X_train, y_train)

train_r2 = model.r2_score(X_train, y_train)
test_r2 = model.r2_score(X_test, y_test)
adj_r2 = model.adjusted_r2_score(X_test, y_test)

print("Train R2:", train_r2)
print("Test R2:", test_r2)
print("Adjusted R2:", adj_r2)

print("Coefficients:")
print(model.coef_)

plot_loss_curve(model, title="Gradient Descent Loss on California Housing")