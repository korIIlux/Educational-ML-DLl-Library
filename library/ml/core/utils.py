from typing import Tuple
import numpy as np
from library.ml.core.exceptions import NotFittedError


def check_array(X: np.ndarray) -> np.ndarray:
    if not isinstance(X, np.ndarray):
        X = np.array(X)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    return X.astype(float, copy=False)


def check_X_y(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = check_array(X)
    y = np.asarray(y)

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows")

    return X, y


def check_is_fitted(estimator, attributes):
    if not isinstance(attributes, list):
        attributes = [attributes]

    for attr in attributes:
        if not hasattr(estimator, attr):
            raise NotFittedError(estimator.__class__.__name__)


def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):

    rng = np.random.default_rng(random_state)

    n_samples = X.shape[0]
    indices = np.arange(n_samples)

    if shuffle:
        rng.shuffle(indices)

    split = int(n_samples * (1 - test_size))

    train_idx = indices[:split]
    test_idx = indices[split:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def batch_iterator(X, y=None, batch_size=32):
    n_samples = X.shape[0]

    for i in range(0, n_samples, batch_size):
        if y is None:
            yield X[i:i + batch_size]
        else:
            yield X[i:i + batch_size], y[i:i + batch_size]


def pairwise_euclidean_distance(X: np.ndarray, squared: bool = False) -> np.ndarray:

    X = check_array(X)

    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    cross = X @ X.T

    dist_sq = X_sq + X_sq.T - 2 * cross
    dist_sq = np.maximum(dist_sq, 0)

    if not squared:
        distances = np.sqrt(dist_sq)
    else:
        distances = dist_sq

    np.fill_diagonal(distances, 0.0)

    return distances