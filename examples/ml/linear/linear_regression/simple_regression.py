from sklearn.datasets import make_regression

from examples.ml.plot_utils import plot_regression_results
from library.ml.linear_model.linear_regression import LinearRegression


X, y = make_regression(
    n_samples=120,
    n_features=1,
    noise=15,
    random_state=42
)


model = LinearRegression(
    method="gd",
    lr=0.05,
    max_iter=3000,
    tol=1e-8,
    random_state=42
)


model.fit(X, y)

r2 = model.r2_score(X, y)

print("Coefficients:", model.coef_)
print("R2 score:", r2)

plot_regression_results(X, y, model, title="Simple Linear Regression")