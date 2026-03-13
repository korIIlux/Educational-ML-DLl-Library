import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean(y_true == y_pred)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)

    matrix = np.zeros((n_classes, n_classes), dtype=int)

    class_to_index = {cls: i for i, cls in enumerate(classes)}

    for yt, yp in zip(y_true, y_pred):
        matrix[class_to_index[yt], class_to_index[yp]] += 1

    return matrix


def precision_score(y_true: np.ndarray, y_pred: np.ndarray):
    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp

    return np.mean(tp / (tp + fp + 1e-15))


def recall_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm)
    fn = np.sum(cm, axis=1) - tp

    return np.mean(tp / (tp + fn + 1e-15))


def f1_score(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    return 2 * (precision * recall) / (precision + recall + 1e-15)