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