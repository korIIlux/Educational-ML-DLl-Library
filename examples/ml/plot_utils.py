import numpy as np
from matplotlib import pyplot as plt


def plot_regression_results(X, y, model, title="Regression Result"):

    if X.shape[1] != 1:
        raise ValueError("plot_regression_results supports only 1D feature data")

    X_sorted = np.sort(X[:, 0])
    X_plot = X_sorted.reshape(-1, 1)

    y_pred = model.predict(X_plot)

    plt.figure(figsize=(8, 5))
    plt.scatter(X[:, 0], y, alpha=0.7)
    plt.plot(X_plot[:, 0], y_pred)

    plt.title(title)
    plt.xlabel("Feature")
    plt.ylabel("Target")
    plt.grid(True)
    plt.show()


def plot_loss_curve(model, title="Training Loss"):

    if not hasattr(model, "loss_history_"):
        raise ValueError("Model has no loss history")

    plt.figure(figsize=(8, 5))
    plt.plot(model.loss_history_)

    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.show()


def plot_decision_boundary(X, y, model, title="Decision Boundary"):

    if X.shape[1] != 2:
        raise ValueError("plot_decision_boundary supports only 2D feature data")

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    preds = model.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, preds, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y)

    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)
    plt.show()
