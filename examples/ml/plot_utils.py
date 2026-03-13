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


def plot_pca_2d(X_transformed, y=None, title="PCA 2D Projection"):
    plt.figure(figsize=(8,6))
    if y is None:
        plt.scatter(X_transformed[:,0], X_transformed[:,1], alpha=0.7)
    else:
        classes = np.unique(y)
        for cls in classes:
            plt.scatter(X_transformed[y==cls,0], X_transformed[y==cls,1], label=str(cls), alpha=0.7)
        plt.legend()
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.grid(True)
    plt.show()


def plot_explained_variance_ratio(pca, title="Explained Variance Ratio"):
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    plt.figure(figsize=(8,5))
    plt.bar(range(1, len(ratios)+1), ratios, alpha=0.5, label="Individual")
    plt.step(range(1, len(cumulative)+1), cumulative, where="mid", label="Cumulative")
    plt.xlabel("Principal Components")
    plt.ylabel("Explained Variance Ratio")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_knn_regression(X, y, model, title="KNN Regression"):
    plt.figure(figsize=(8,6))
    plt.scatter(X[:,0], y, color='blue', label='True', alpha=0.6)
    y_pred = model.predict(X)
    plt.scatter(X[:,0], y_pred, color='red', label='Predicted', alpha=0.6)
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Target")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_cosine_2d(vectors, queries, top_ids, title="Cosine Similarity Search"):
    plt.figure(figsize=(8,6))
    plt.scatter(vectors[:,0], vectors[:,1], c='blue', label='Database')
    plt.scatter(queries[:,0], queries[:,1], c='red', marker='x', label='Query', s=100)

    for i, query in enumerate(queries):
        for idx in top_ids[i]:
            plt.plot([query[0], vectors[idx,0]], [query[1], vectors[idx,1]], 'k--', alpha=0.5)

    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_topk_scores(scores, top_ids, query_idx=0, title="Top-k Cosine Similarities"):
    plt.figure(figsize=(8,5))
    ids = top_ids[query_idx]
    s = scores[query_idx]
    plt.bar(range(len(ids)), s, tick_label=[str(i) for i in ids], alpha=0.7)
    plt.title(title + f" (Query {query_idx})")
    plt.xlabel("Vector ID")
    plt.ylabel("Cosine Similarity")
    plt.grid(True)
    plt.show()


def plot_clusters_2d(X, labels, centroids=None, title="KMeans Clusters"):
    plt.scatter(X[:,0], X[:,1], c=labels, cmap='viridis', edgecolor='k', alpha=0.7)
    if centroids is not None:
        plt.scatter(centroids[:,0], centroids[:,1], s=200, c='red', marker='X')
    plt.title(title)
    plt.show()


def plot_elbow(k_range, inertias, title="Elbow Method"):
    plt.plot(k_range, inertias, marker='o')
    plt.xlabel("Number of clusters k")
    plt.ylabel("WCSS (inertia)")
    plt.title(title)
    plt.show()


def plot_dbscan_clusters(X, labels, title="DBSCAN Clusters"):

    unique_labels = set(labels)

    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    plt.figure(figsize=(6, 5))

    for label, color in zip(unique_labels, colors):

        if label == -1:
            color = "black"
            marker = "x"
            label_name = "noise"
        else:
            marker = "o"
            label_name = f"cluster {label}"

        mask = labels == label

        plt.scatter(
            X[mask, 0],
            X[mask, 1],
            c=[color],
            marker=marker,
            label=label_name,
            alpha=0.7
        )

    plt.title(title)
    plt.legend()
    plt.show()
